//! Deterministic bit-accurate `sm_120`/`sm_120a` CTA and Multi-CTA Cluster PTX simulator.
//!
//! Calibrated bit-for-bit against real Blackwell (`sm_120`) silicon (`tests/silicon_calibration.rs`)
//! and used for concrete counterexample witness replay.

use super::numerics::{
    bf16_to_f32, cvt_e2m1x2_to_f16x2, cvt_e4m3x2_to_f16x2, e2m1_to_f32, e4m3_to_f32, f16_to_f32,
    f32_to_bf16_rn, f32_to_f16_rn, ue4m3_to_f32, ue8m0_to_f32,
};
use crate::ptx::ast::{
    MmaDescriptor, Operand, PtxInst, PtxModule, PtxStmt, ptx_elem_bytes, ptx_type_bytes,
    ptx_vec_len,
};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use verikernel_core::ir::MmaKind;

/// Simulated launch configuration and concrete memory/parameter image.
#[derive(Clone, Debug)]
pub struct SimConfig {
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub cluster_ctas: u32,
    pub smem_bytes: usize,
    pub pdl_enabled: bool,
    /// Parameter names that are PDL-dependent (traps if read before `griddepcontrol.wait`).
    pub pdl_dependent_params: BTreeSet<String>,
    /// Parameter name -> raw global buffer bytes (each buffer placed at a distinct 64-bit base).
    pub buffers: BTreeMap<String, Vec<u8>>,
    /// Scalar parameter values encoded as raw 64-bit little-endian bits.
    pub scalars: BTreeMap<String, u64>,
    pub max_steps_per_cta: usize,
}

impl Default for SimConfig {
    fn default() -> Self {
        Self {
            grid: [1, 1, 1],
            block: [32, 1, 1],
            cluster_ctas: 1,
            smem_bytes: 65_536,
            pdl_enabled: false,
            pdl_dependent_params: BTreeSet::new(),
            buffers: BTreeMap::new(),
            scalars: BTreeMap::new(),
            max_steps_per_cta: 200_000,
        }
    }
}

/// Output memory snapshot after deterministic simulation completes.
#[derive(Clone, Debug)]
pub struct SimOutput {
    pub buffers: BTreeMap<String, Vec<u8>>,
    pub total_instructions: usize,
}

/// Runtime trap detected during simulation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SimError {
    pub line: u32,
    pub kind: SimErrorKind,
    pub message: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SimErrorKind {
    GlobalOob,
    SharedOob,
    PdlReadBeforeWait,
    ItsMaskMismatch,
    BarrierDivergence,
    MbarrierProtocol,
    UnsupportedInstruction,
    StepLimitExceeded,
    InvalidOperand,
    ParameterAlias,
}

impl fmt::Display for SimError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "sim:{}: {:?}: {}", self.line, self.kind, self.message)
    }
}

const BUF_ADDR_STRIDE: u64 = 1u64 << 32;
const BUF_ADDR_BASE: u64 = 1u64 << 36;
const CLUSTER_SMEM_STRIDE: u32 = 1u32 << 24;

struct GlobalMemory {
    regions: Vec<(u64, String, Vec<u8>, bool)>,
    name_to_base: BTreeMap<String, u64>,
}

impl GlobalMemory {
    fn from_config(cfg: &SimConfig) -> Result<Self, SimError> {
        let mut regions = Vec::new();
        let mut name_to_base = BTreeMap::new();
        for (idx, (name, bytes)) in cfg.buffers.iter().enumerate() {
            if (bytes.len() as u64) > BUF_ADDR_STRIDE {
                return Err(SimError {
                    line: 1,
                    kind: SimErrorKind::GlobalOob,
                    message: format!(
                        "buffer `{name}` length {} exceeds per-region address stride {BUF_ADDR_STRIDE}",
                        bytes.len()
                    ),
                });
            }
            if cfg.scalars.contains_key(name) {
                return Err(SimError {
                    line: 1,
                    kind: SimErrorKind::ParameterAlias,
                    message: format!("parameter `{name}` is bound in both `buffers` and `scalars`"),
                });
            }
            let base = BUF_ADDR_BASE + (idx as u64) * BUF_ADDR_STRIDE;
            let pdl_dep = cfg.pdl_enabled && cfg.pdl_dependent_params.contains(name);
            name_to_base.insert(name.clone(), base);
            regions.push((base, name.clone(), bytes.clone(), pdl_dep));
        }
        let mapped_end = BUF_ADDR_BASE.saturating_add((regions.len() as u64) * BUF_ADDR_STRIDE);
        for (sname, &val) in &cfg.scalars {
            if !regions.is_empty() && val >= BUF_ADDR_BASE && val < mapped_end {
                return Err(SimError {
                    line: 1,
                    kind: SimErrorKind::ParameterAlias,
                    message: format!(
                        "scalar parameter `{sname}` (0x{val:016x}) aliases mapped global memory range [0x{BUF_ADDR_BASE:016x}, 0x{mapped_end:016x})"
                    ),
                });
            }
        }
        Ok(Self {
            regions,
            name_to_base,
        })
    }

    fn read_bytes(
        &self,
        addr: u64,
        len: usize,
        pdl_waited: bool,
        line: u32,
    ) -> Result<Vec<u8>, SimError> {
        for (base, name, data, pdl_dep) in &self.regions {
            if addr >= *base && addr < *base + BUF_ADDR_STRIDE {
                if *pdl_dep && !pdl_waited {
                    return Err(SimError {
                        line,
                        kind: SimErrorKind::PdlReadBeforeWait,
                        message: format!(
                            "load from PDL-dependent `{name}` before griddepcontrol.wait"
                        ),
                    });
                }
                let off = (addr - *base) as usize;
                let end = off.checked_add(len).ok_or_else(|| SimError {
                    line,
                    kind: SimErrorKind::GlobalOob,
                    message: format!("global read offset overflow on `{name}`"),
                })?;
                let slice = data.get(off..end).ok_or_else(|| SimError {
                    line,
                    kind: SimErrorKind::GlobalOob,
                    message: format!(
                        "global read OOB on `{name}`: [{off}..{end}) exceeds {} bytes",
                        data.len()
                    ),
                })?;
                return Ok(slice.to_vec());
            }
        }
        Err(SimError {
            line,
            kind: SimErrorKind::GlobalOob,
            message: format!("global read at unmapped address 0x{addr:016x}"),
        })
    }

    fn write_bytes(&mut self, addr: u64, bytes: &[u8], line: u32) -> Result<(), SimError> {
        for (base, name, data, _) in &mut self.regions {
            if addr >= *base && addr < *base + BUF_ADDR_STRIDE {
                let off = (addr - *base) as usize;
                let end = off.checked_add(bytes.len()).ok_or_else(|| SimError {
                    line,
                    kind: SimErrorKind::GlobalOob,
                    message: format!("global write offset overflow on `{name}`"),
                })?;
                let total = data.len();
                let dst = data.get_mut(off..end).ok_or_else(|| SimError {
                    line,
                    kind: SimErrorKind::GlobalOob,
                    message: format!(
                        "global write OOB on `{name}`: [{off}..{end}) exceeds {total} bytes"
                    ),
                })?;
                dst.copy_from_slice(bytes);
                return Ok(());
            }
        }
        Err(SimError {
            line,
            kind: SimErrorKind::GlobalOob,
            message: format!("global write at unmapped address 0x{addr:016x}"),
        })
    }

    fn into_map(self) -> BTreeMap<String, Vec<u8>> {
        self.regions
            .into_iter()
            .map(|(_, n, d, _)| (n, d))
            .collect()
    }
}

/// Immutable per-CTA execution context shared across all simulator helpers.
struct ExecCtx<'a> {
    ctaid: [u32; 3],
    nctaid: [u32; 3],
    ntid: [u32; 3],
    rank: u32,
    nrank: u32,
    param_vals: &'a BTreeMap<String, u64>,
    smem_syms: &'a BTreeMap<String, u32>,
    labels: &'a BTreeMap<String, usize>,
}

impl<'a> ExecCtx<'a> {
    fn get_u64(&self, t: &ThreadState, name: &str) -> u64 {
        match name {
            "%tid.x" => u64::from(t.tid[0]),
            "%tid.y" => u64::from(t.tid[1]),
            "%tid.z" => u64::from(t.tid[2]),
            "%ntid.x" => u64::from(self.ntid[0]),
            "%ntid.y" => u64::from(self.ntid[1]),
            "%ntid.z" => u64::from(self.ntid[2]),
            "%ctaid.x" => u64::from(self.ctaid[0]),
            "%ctaid.y" => u64::from(self.ctaid[1]),
            "%ctaid.z" => u64::from(self.ctaid[2]),
            "%nctaid.x" => u64::from(self.nctaid[0]),
            "%nctaid.y" => u64::from(self.nctaid[1]),
            "%nctaid.z" => u64::from(self.nctaid[2]),
            "%laneid" => u64::from(t.flat_tid & 31),
            "%warpid" => u64::from(t.flat_tid >> 5),
            "%cluster_ctarank" => u64::from(self.rank),
            "%cluster_nctarank" => u64::from(self.nrank),
            _ => t.regs.get(name).copied().unwrap_or(0),
        }
    }

    fn get_f32(&self, t: &ThreadState, name: &str) -> f32 {
        f32::from_bits(self.get_u64(t, name) as u32)
    }

    fn eval_u64(&self, op: &Operand, t: &ThreadState, line: u32) -> Result<u64, SimError> {
        match op {
            Operand::Reg(r) => Ok(self.get_u64(t, r)),
            Operand::ImmInt(v) => Ok(*v as u64),
            Operand::ImmF32Bits(b) => Ok(u64::from(*b)),
            Operand::ImmF64Bits(b) => Ok(*b),
            Operand::Ident(name) => {
                self.smem_syms
                    .get(name)
                    .map(|&o| u64::from(o))
                    .ok_or_else(|| SimError {
                        line,
                        kind: SimErrorKind::InvalidOperand,
                        message: format!("unknown shared/symbol identifier `{name}`"),
                    })
            }
            _ => Err(SimError {
                line,
                kind: SimErrorKind::InvalidOperand,
                message: format!("cannot evaluate `{op}` as integer operand"),
            }),
        }
    }

    fn eval_f32(&self, op: &Operand, t: &ThreadState, line: u32) -> Result<f32, SimError> {
        match op {
            Operand::Reg(r) => Ok(self.get_f32(t, r)),
            Operand::ImmF32Bits(b) => Ok(f32::from_bits(*b)),
            Operand::ImmInt(v) => Ok(*v as f32),
            _ => Err(SimError {
                line,
                kind: SimErrorKind::InvalidOperand,
                message: format!("cannot evaluate `{op}` as f32 operand"),
            }),
        }
    }

    fn eval_mem_addr(&self, op: &Operand, t: &ThreadState, line: u32) -> Result<u64, SimError> {
        match op {
            Operand::Mem { base, offset } => {
                let b = if base.starts_with('%') {
                    self.get_u64(t, base)
                } else {
                    self.smem_syms
                        .get(base)
                        .map(|&s| u64::from(s))
                        .ok_or_else(|| SimError {
                            line,
                            kind: SimErrorKind::InvalidOperand,
                            message: format!("unknown memory base symbol `{base}`"),
                        })?
                };
                Ok(b.wrapping_add(*offset as u64))
            }
            _ => self.eval_u64(op, t, line),
        }
    }
}

fn req_op(inst: &PtxInst, idx: usize) -> Result<&Operand, SimError> {
    inst.operands.get(idx).ok_or_else(|| SimError {
        line: inst.line,
        kind: SimErrorKind::InvalidOperand,
        message: format!(
            "instruction `{}` missing operand {idx}",
            inst.full_mnemonic()
        ),
    })
}

fn req_reg(inst: &PtxInst, idx: usize) -> Result<&str, SimError> {
    match req_op(inst, idx)? {
        Operand::Reg(r) => Ok(r.as_str()),
        other => Err(SimError {
            line: inst.line,
            kind: SimErrorKind::InvalidOperand,
            message: format!(
                "expected register at operand {idx} of `{}`, got `{other}`",
                inst.full_mnemonic()
            ),
        }),
    }
}

#[derive(Clone, Debug)]
struct PendingCopy {
    dst_smem: usize,
    data: Vec<u8>,
}

#[derive(Clone, Debug, Default)]
struct MbarrierObj {
    initialized: bool,
    completed_phases: u32,
    phase_armed: bool,
    expected_tx: u32,
    completed_tx: u32,
}

impl MbarrierObj {
    fn maybe_complete_phase(&mut self) {
        if self.initialized && self.phase_armed && self.completed_tx >= self.expected_tx {
            self.completed_tx -= self.expected_tx;
            self.expected_tx = 0;
            self.phase_armed = false;
            self.completed_phases = self.completed_phases.saturating_add(1);
        }
    }
}

#[derive(Clone, Debug)]
struct ThreadState {
    tid: [u32; 3],
    flat_tid: u32,
    pc: usize,
    done: bool,
    pdl_waited: bool,
    regs: BTreeMap<String, u64>,
    preds: BTreeMap<String, bool>,
    open_cp: Vec<PendingCopy>,
    cp_fifo: Vec<Vec<PendingCopy>>,
}

impl ThreadState {
    fn new(tid: [u32; 3], flat_tid: u32) -> Self {
        Self {
            tid,
            flat_tid,
            pc: 0,
            done: false,
            pdl_waited: false,
            regs: BTreeMap::new(),
            preds: BTreeMap::new(),
            open_cp: Vec::new(),
            cp_fifo: Vec::new(),
        }
    }

    fn set_u64(&mut self, name: &str, val: u64) {
        self.regs.insert(name.to_string(), val);
    }

    fn set_f32(&mut self, name: &str, val: f32) {
        self.regs.insert(name.to_string(), u64::from(val.to_bits()));
    }
}

struct CtaState {
    ctaid: [u32; 3],
    cluster_rank: u32,
    smem: Vec<u8>,
    mbarriers: BTreeMap<usize, MbarrierObj>,
    threads: Vec<ThreadState>,
}

fn decode_smem_addr(
    raw: u32,
    cur_cta: usize,
    n_ctas: usize,
    is_cluster: bool,
    line: u32,
) -> Result<(usize, usize), SimError> {
    if is_cluster {
        let r = (raw / CLUSTER_SMEM_STRIDE) as usize;
        let o = (raw % CLUSTER_SMEM_STRIDE) as usize;
        if r >= n_ctas {
            return Err(SimError {
                line,
                kind: SimErrorKind::SharedOob,
                message: format!("cluster CTA rank {r} out of bounds (cluster size {n_ctas})"),
            });
        }
        Ok((r, o))
    } else {
        Ok((cur_cta, raw as usize))
    }
}

/// Executes a parsed `PtxModule`'s target entry deterministically across the configured grid/cluster.
pub fn simulate_grid(
    module: &PtxModule,
    entry_name: &str,
    cfg: &SimConfig,
) -> Result<SimOutput, SimError> {
    let entry = module.entry(entry_name).ok_or_else(|| SimError {
        line: 1,
        kind: SimErrorKind::InvalidOperand,
        message: format!("PTX module does not contain `.entry {entry_name}`"),
    })?;

    let mut seen_params: BTreeSet<&str> = BTreeSet::new();
    for p in &entry.params {
        if !seen_params.insert(p.name.as_str()) {
            return Err(SimError {
                line: 1,
                kind: SimErrorKind::ParameterAlias,
                message: format!("duplicate PTX entry parameter `{}`", p.name),
            });
        }
    }

    let mut gmem = GlobalMemory::from_config(cfg)?;
    let mut insts: Vec<&PtxInst> = Vec::new();
    let mut labels: BTreeMap<String, usize> = BTreeMap::new();
    for st in &entry.stmts {
        match st {
            PtxStmt::Label { name, .. } => {
                labels.insert(name.clone(), insts.len());
            }
            PtxStmt::Inst(inst) => insts.push(inst),
        }
    }

    // Build shared symbol offset map from both static `.shared` and module `.extern .shared`.
    let mut smem_syms: BTreeMap<String, u32> = BTreeMap::new();
    let mut smem_cursor: u32 = 0;
    for sm in &entry.shared {
        let align = sm.align.max(1);
        smem_cursor = (smem_cursor + align - 1) & !(align - 1);
        smem_syms.insert(sm.name.clone(), smem_cursor);
        let elem_sz = ptx_type_bytes(&sm.elem_type).unwrap_or(4);
        let bytes = sm.count.unwrap_or(0).saturating_mul(elem_sz);
        smem_cursor = smem_cursor.saturating_add(bytes);
    }
    let dyn_smem_base = (smem_cursor + 127) & !127;
    for sm in &module.extern_shared {
        if sm.is_extern {
            smem_syms.insert(sm.name.clone(), dyn_smem_base);
        } else {
            let align = sm.align.max(1);
            smem_cursor = (smem_cursor + align - 1) & !(align - 1);
            smem_syms.insert(sm.name.clone(), smem_cursor);
            let elem_sz = ptx_type_bytes(&sm.elem_type).unwrap_or(4);
            let bytes = sm.count.unwrap_or(0).saturating_mul(elem_sz);
            smem_cursor = smem_cursor.saturating_add(bytes);
        }
    }

    let mut param_vals: BTreeMap<String, u64> = BTreeMap::new();
    for p in &entry.params {
        if let Some(&base) = gmem.name_to_base.get(&p.name) {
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

    let mut total_instructions = 0usize;
    for cluster_chunk in all_ctas.chunks(cluster_size as usize) {
        let nrank = cluster_chunk.len() as u32;
        let mut ctas: Vec<CtaState> = cluster_chunk
            .iter()
            .enumerate()
            .map(|(rank, &ctaid)| {
                let mut threads = Vec::new();
                let mut flat = 0u32;
                for tz in 0..cfg.block[2] {
                    for ty in 0..cfg.block[1] {
                        for tx in 0..cfg.block[0] {
                            threads.push(ThreadState::new([tx, ty, tz], flat));
                            flat += 1;
                        }
                    }
                }
                CtaState {
                    ctaid,
                    cluster_rank: rank as u32,
                    smem: vec![0u8; cfg.smem_bytes.max(dyn_smem_base as usize + 4096)],
                    mbarriers: BTreeMap::new(),
                    threads,
                }
            })
            .collect();

        let mut step = 0usize;
        while ctas.iter().any(|c| c.threads.iter().any(|t| !t.done)) {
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
            let all_at_cluster_wait = ctas.iter().all(|c| {
                c.threads.iter().all(|t| {
                    t.done
                        || insts.get(t.pc).is_some_and(|ins| {
                            ins.opcode == "barrier"
                                && ins.has_modifier("cluster")
                                && ins.has_modifier("wait")
                        })
                })
            });
            if all_at_cluster_wait {
                if ctas.iter().any(|c| c.threads.iter().any(|t| t.done)) {
                    let wait_line = ctas
                        .iter()
                        .flat_map(|c| c.threads.iter())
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
                for cta in &mut ctas {
                    for t in &mut cta.threads {
                        t.pc += 1;
                        total_instructions += 1;
                    }
                }
                continue;
            }

            let mut any_progress = false;
            for c_idx in 0..ctas.len() {
                // Check if all active threads in this CTA are parked at the same `bar.sync`.
                let active_pcs: BTreeSet<usize> = ctas[c_idx]
                    .threads
                    .iter()
                    .filter(|t| !t.done)
                    .map(|t| t.pc)
                    .collect();
                if active_pcs.len() == 1
                    && let Some(&pc) = active_pcs.iter().next()
                    && let Some(ins) = insts.get(pc)
                    && ((ins.opcode == "bar" && ins.has_modifier("sync"))
                        || (ins.opcode == "barrier" && ins.has_modifier("sync")))
                {
                    if ins.guard.is_some() {
                        return Err(SimError {
                            line: ins.line,
                            kind: SimErrorKind::BarrierDivergence,
                            message: "predicated bar.sync is forbidden".to_string(),
                        });
                    }
                    if ctas[c_idx].threads.iter().any(|t| t.done) {
                        return Err(SimError {
                            line: ins.line,
                            kind: SimErrorKind::BarrierDivergence,
                            message: "bar.sync reached after subset of threads already exited"
                                .to_string(),
                        });
                    }
                    for t in &mut ctas[c_idx].threads {
                        t.pc += 1;
                        total_instructions += 1;
                    }
                    any_progress = true;
                    continue;
                }

                let ctx = ExecCtx {
                    ctaid: ctas[c_idx].ctaid,
                    nctaid: cfg.grid,
                    ntid: cfg.block,
                    rank: ctas[c_idx].cluster_rank,
                    nrank,
                    param_vals: &param_vals,
                    smem_syms: &smem_syms,
                    labels: &labels,
                };

                let n_threads = ctas[c_idx].threads.len();
                let n_warps = n_threads.div_ceil(32);
                for w in 0..n_warps {
                    let w_start = w * 32;
                    let w_end = (w_start + 32).min(n_threads);

                    let Some(min_pc) = ctas[c_idx].threads[w_start..w_end]
                        .iter()
                        .filter(|t| !t.done)
                        .map(|t| t.pc)
                        .min()
                    else {
                        continue;
                    };
                    let Some(inst) = insts.get(min_pc).copied() else {
                        for t in &mut ctas[c_idx].threads[w_start..w_end] {
                            if !t.done && t.pc == min_pc {
                                t.done = true;
                            }
                        }
                        any_progress = true;
                        continue;
                    };

                    if (inst.opcode == "bar" && inst.has_modifier("sync"))
                        || (inst.opcode == "barrier"
                            && (inst.has_modifier("sync") || inst.has_modifier("wait")))
                    {
                        continue;
                    }

                    let mut at_pc_lanes = Vec::new();
                    let mut exec_lanes = Vec::new();
                    let mut active_mask: u32 = 0;
                    for lane in 0..(w_end - w_start) {
                        let t = &ctas[c_idx].threads[w_start + lane];
                        if !t.done && t.pc == min_pc {
                            at_pc_lanes.push(lane);
                            let pred_ok = match &inst.guard {
                                None => true,
                                Some(g) => {
                                    let pv = t.preds.get(&g.pred_reg).copied().unwrap_or(false);
                                    if g.negated { !pv } else { pv }
                                }
                            };
                            if pred_ok {
                                exec_lanes.push(lane);
                                active_mask |= 1u32 << lane;
                            }
                        }
                    }

                    match inst.opcode.as_str() {
                        "elect" => {
                            execute_elect(
                                inst,
                                &mut ctas[c_idx],
                                w_start,
                                &exec_lanes,
                                active_mask,
                                &ctx,
                            )?;
                            advance_lanes(&mut ctas[c_idx].threads, w_start, &at_pc_lanes);
                            total_instructions += at_pc_lanes.len();
                            any_progress = true;
                            continue;
                        }
                        "shfl" => {
                            execute_shfl(
                                inst,
                                &mut ctas[c_idx],
                                w_start,
                                &exec_lanes,
                                active_mask,
                                &ctx,
                            )?;
                            advance_lanes(&mut ctas[c_idx].threads, w_start, &at_pc_lanes);
                            total_instructions += at_pc_lanes.len();
                            any_progress = true;
                            continue;
                        }
                        "ldmatrix" => {
                            execute_ldmatrix(inst, &mut ctas[c_idx], w_start, active_mask, &ctx)?;
                            advance_lanes(&mut ctas[c_idx].threads, w_start, &at_pc_lanes);
                            total_instructions += at_pc_lanes.len();
                            any_progress = true;
                            continue;
                        }
                        "mma" => {
                            execute_mma(inst, &mut ctas[c_idx], w_start, active_mask, &ctx)?;
                            advance_lanes(&mut ctas[c_idx].threads, w_start, &at_pc_lanes);
                            total_instructions += at_pc_lanes.len();
                            any_progress = true;
                            continue;
                        }
                        _ => {}
                    }

                    for &lane in &at_pc_lanes {
                        let tidx = w_start + lane;
                        if !exec_lanes.contains(&lane) {
                            ctas[c_idx].threads[tidx].pc += 1;
                            total_instructions += 1;
                            any_progress = true;
                            continue;
                        }
                        let jumped =
                            execute_scalar_inst(inst, &mut ctas, c_idx, tidx, &mut gmem, &ctx)?;
                        if !jumped && !ctas[c_idx].threads[tidx].done {
                            ctas[c_idx].threads[tidx].pc += 1;
                        }
                        total_instructions += 1;
                        any_progress = true;
                    }
                }
            }

            if !any_progress {
                let stuck_line = ctas
                    .iter()
                    .flat_map(|c| c.threads.iter())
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

fn advance_lanes(threads: &mut [ThreadState], w_start: usize, lanes: &[usize]) {
    for &lane in lanes {
        threads[w_start + lane].pc += 1;
    }
}

fn execute_elect(
    inst: &PtxInst,
    cta: &mut CtaState,
    w_start: usize,
    exec_lanes: &[usize],
    active_mask: u32,
    ctx: &ExecCtx<'_>,
) -> Result<(), SimError> {
    if exec_lanes.is_empty() {
        return Ok(());
    }
    let first_t = &cta.threads[w_start + exec_lanes[0]];
    let mask = ctx.eval_u64(req_op(inst, 1)?, first_t, inst.line)? as u32;
    if mask == 0 || (active_mask & mask) != mask {
        return Err(SimError {
            line: inst.line,
            kind: SimErrorKind::ItsMaskMismatch,
            message: format!(
                "elect.sync membermask 0x{mask:08x} mismatches active 0x{active_mask:08x}"
            ),
        });
    }
    let elected_lane = mask.trailing_zeros() as usize;
    let dst_op = req_op(inst, 0)?;
    for &lane in exec_lanes {
        let th = &mut cta.threads[w_start + lane];
        let is_leader = lane == elected_lane;
        match dst_op {
            Operand::DualReg(r, p) => {
                if r != "_" {
                    th.set_u64(r, u64::from(mask));
                }
                if p != "_" {
                    th.preds.insert(p.clone(), is_leader);
                }
            }
            Operand::Reg(p) => {
                th.preds.insert(p.clone(), is_leader);
            }
            _ => {
                return Err(SimError {
                    line: inst.line,
                    kind: SimErrorKind::InvalidOperand,
                    message: "elect.sync invalid destination operand".to_string(),
                });
            }
        }
    }
    Ok(())
}

fn execute_shfl(
    inst: &PtxInst,
    cta: &mut CtaState,
    w_start: usize,
    exec_lanes: &[usize],
    active_mask: u32,
    ctx: &ExecCtx<'_>,
) -> Result<(), SimError> {
    if exec_lanes.is_empty() {
        return Ok(());
    }
    let dst_op = req_op(inst, 0)?;
    let src_op = req_op(inst, 1)?;
    let bval_op = req_op(inst, 2)?;
    let cval_op = req_op(inst, 3)?;
    let mask_op = req_op(inst, 4)?;

    let first_t = &cta.threads[w_start + exec_lanes[0]];
    let membermask = ctx.eval_u64(mask_op, first_t, inst.line)? as u32;
    if (active_mask & membermask) != membermask || (active_mask & !membermask) != 0 {
        return Err(SimError {
            line: inst.line,
            kind: SimErrorKind::ItsMaskMismatch,
            message: format!(
                "shfl.sync membermask 0x{membermask:08x} disagrees with active lanes 0x{active_mask:08x}"
            ),
        });
    }

    let mut src_vals = [0u32; 32];
    for &lane in exec_lanes {
        src_vals[lane] = ctx.eval_u64(src_op, &cta.threads[w_start + lane], inst.line)? as u32;
    }

    let mode = if inst.has_modifier("bfly") {
        "bfly"
    } else if inst.has_modifier("down") {
        "down"
    } else if inst.has_modifier("up") {
        "up"
    } else if inst.has_modifier("idx") {
        "idx"
    } else {
        return Err(SimError {
            line: inst.line,
            kind: SimErrorKind::UnsupportedInstruction,
            message: format!("unsupported shfl mode `{}`", inst.full_mnemonic()),
        });
    };

    for &lane in exec_lanes {
        let th = &cta.threads[w_start + lane];
        let bval = (ctx.eval_u64(bval_op, th, inst.line)? & 0x1f) as usize;
        let cval = ctx.eval_u64(cval_op, th, inst.line)? as u32;
        let clamp = (cval & 0x1f) as usize;
        let segmask = ((cval >> 8) & 0x1f) as usize;
        let max_lane = (lane & segmask) | (clamp & !segmask);
        let min_lane = lane & segmask;

        let (src_lane, in_bounds) = match mode {
            "bfly" => {
                let j = lane ^ bval;
                if j <= max_lane {
                    (j, true)
                } else {
                    (lane, false)
                }
            }
            "down" => {
                let j = lane + bval;
                if j <= max_lane {
                    (j, true)
                } else {
                    (lane, false)
                }
            }
            "up" => {
                let low_clamp = clamp | min_lane;
                if lane >= bval && lane - bval >= low_clamp {
                    (lane - bval, true)
                } else {
                    (lane, false)
                }
            }
            _ => {
                let j = min_lane | (bval & !segmask);
                if j <= max_lane {
                    (j, true)
                } else {
                    (lane, false)
                }
            }
        };
        let out_val = src_vals[src_lane];
        let th_mut = &mut cta.threads[w_start + lane];
        match dst_op {
            Operand::Reg(r) => th_mut.set_u64(r, u64::from(out_val)),
            Operand::DualReg(r, p) => {
                if r != "_" {
                    th_mut.set_u64(r, u64::from(out_val));
                }
                if p != "_" {
                    th_mut.preds.insert(p.clone(), in_bounds);
                }
            }
            _ => {
                return Err(SimError {
                    line: inst.line,
                    kind: SimErrorKind::InvalidOperand,
                    message: "shfl.sync invalid destination operand".to_string(),
                });
            }
        }
    }
    Ok(())
}

fn execute_ldmatrix(
    inst: &PtxInst,
    cta: &mut CtaState,
    w_start: usize,
    active_mask: u32,
    ctx: &ExecCtx<'_>,
) -> Result<(), SimError> {
    if active_mask != 0xffff_ffff {
        return Err(SimError {
            line: inst.line,
            kind: SimErrorKind::ItsMaskMismatch,
            message: format!("ldmatrix requires full warp active, got 0x{active_mask:08x}"),
        });
    }
    let count: usize = if inst.has_modifier("x4") {
        4
    } else if inst.has_modifier("x2") {
        2
    } else {
        1
    };
    let trans = inst.has_modifier("trans");
    let dst_regs = extract_tuple_regs(req_op(inst, 0)?);
    if dst_regs.len() != count {
        return Err(SimError {
            line: inst.line,
            kind: SimErrorKind::InvalidOperand,
            message: format!(
                "ldmatrix expected {count} dest regs, got {}",
                dst_regs.len()
            ),
        });
    }
    let addr_op = req_op(inst, 1)?;
    let mut mats = [[[0u16; 8]; 8]; 4];
    for (m, mat) in mats.iter_mut().enumerate().take(count) {
        for (r, row) in mat.iter_mut().enumerate() {
            let src_lane = m * 8 + r;
            let base =
                ctx.eval_mem_addr(addr_op, &cta.threads[w_start + src_lane], inst.line)? as usize;
            let slice = cta.smem.get(base..base + 16).ok_or_else(|| SimError {
                line: inst.line,
                kind: SimErrorKind::SharedOob,
                message: format!(
                    "ldmatrix OOB at smem offset {base} + 16 > {}",
                    cta.smem.len()
                ),
            })?;
            for (c, cell) in row.iter_mut().enumerate() {
                *cell = u16::from_le_bytes([slice[2 * c], slice[2 * c + 1]]);
            }
        }
    }
    for lane in 0..32 {
        let g = lane / 4;
        let t = lane % 4;
        for (m, dst_reg) in dst_regs.iter().enumerate().take(count) {
            let (lo, hi) = if !trans {
                (mats[m][g][2 * t], mats[m][g][2 * t + 1])
            } else {
                (mats[m][2 * t][g], mats[m][2 * t + 1][g])
            };
            let packed = u32::from(lo) | (u32::from(hi) << 16);
            cta.threads[w_start + lane].set_u64(dst_reg, u64::from(packed));
        }
    }
    Ok(())
}

fn extract_tuple_regs(op: &Operand) -> Vec<String> {
    match op {
        Operand::Tuple(v) => v
            .iter()
            .filter_map(|o| {
                if let Operand::Reg(r) = o {
                    Some(r.clone())
                } else {
                    None
                }
            })
            .collect(),
        _ => Vec::new(),
    }
}

fn extract_selector_pair(op: &Operand, line: u32) -> Result<(usize, usize), SimError> {
    match op {
        Operand::Tuple(v) if v.len() == 2 => {
            let a = match v[0] {
                Operand::ImmInt(x) if x >= 0 => x as usize,
                _ => {
                    return Err(SimError {
                        line,
                        kind: SimErrorKind::InvalidOperand,
                        message: "invalid MMA scale selector byte_id".to_string(),
                    });
                }
            };
            let b = match v[1] {
                Operand::ImmInt(x) if x >= 0 => x as usize,
                _ => {
                    return Err(SimError {
                        line,
                        kind: SimErrorKind::InvalidOperand,
                        message: "invalid MMA scale selector tid".to_string(),
                    });
                }
            };
            Ok((a, b))
        }
        _ => Err(SimError {
            line,
            kind: SimErrorKind::InvalidOperand,
            message: "expected `{byte_id, tid}` scale selector tuple".to_string(),
        }),
    }
}

fn execute_mma(
    inst: &PtxInst,
    cta: &mut CtaState,
    w_start: usize,
    active_mask: u32,
    ctx: &ExecCtx<'_>,
) -> Result<(), SimError> {
    if active_mask != 0xffff_ffff {
        return Err(SimError {
            line: inst.line,
            kind: SimErrorKind::ItsMaskMismatch,
            message: format!("mma.sync requires full warp active, got 0x{active_mask:08x}"),
        });
    }
    let desc = MmaDescriptor::parse(inst).map_err(|message| SimError {
        line: inst.line,
        kind: SimErrorKind::UnsupportedInstruction,
        message,
    })?;
    let d_regs = extract_tuple_regs(req_op(inst, 0)?);
    let a_regs = extract_tuple_regs(req_op(inst, 1)?);
    let b_regs = extract_tuple_regs(req_op(inst, 2)?);
    let c_regs = extract_tuple_regs(req_op(inst, 3)?);
    if d_regs.len() != 4 || a_regs.len() != 4 || b_regs.len() != 2 || c_regs.len() != 4 {
        return Err(SimError {
            line: inst.line,
            kind: SimErrorKind::InvalidOperand,
            message: "mma.sync operand register tuple count mismatch".to_string(),
        });
    }

    let mut a_raw = [[0u32; 4]; 32];
    let mut b_raw = [[0u32; 2]; 32];
    let mut c_f32 = [[0.0f32; 4]; 32];
    for lane in 0..32 {
        let th = &cta.threads[w_start + lane];
        for i in 0..4 {
            a_raw[lane][i] = ctx.get_u64(th, &a_regs[i]) as u32;
            c_f32[lane][i] = ctx.get_f32(th, &c_regs[i]);
        }
        for i in 0..2 {
            b_raw[lane][i] = ctx.get_u64(th, &b_regs[i]) as u32;
        }
    }

    let mut d_mat = [[0.0f32; 8]; 16];
    for (lane, c_lane) in c_f32.iter().enumerate() {
        let g = lane / 4;
        let t = lane % 4;
        d_mat[g][2 * t] = c_lane[0];
        d_mat[g][2 * t + 1] = c_lane[1];
        d_mat[g + 8][2 * t] = c_lane[2];
        d_mat[g + 8][2 * t + 1] = c_lane[3];
    }

    match desc.kind {
        MmaKind::M16N8K64NvFp4 => {
            let mut a_mat = [[0.0f32; 64]; 16];
            let mut b_mat = [[0.0f32; 64]; 8];
            for lane in 0..32 {
                let g = lane / 4;
                let t = lane % 4;
                for nib in 0..8 {
                    a_mat[g][t * 8 + nib] =
                        e2m1_to_f32(((a_raw[lane][0] >> (4 * nib)) & 0xf) as u8);
                    a_mat[g + 8][t * 8 + nib] =
                        e2m1_to_f32(((a_raw[lane][1] >> (4 * nib)) & 0xf) as u8);
                    a_mat[g][32 + t * 8 + nib] =
                        e2m1_to_f32(((a_raw[lane][2] >> (4 * nib)) & 0xf) as u8);
                    a_mat[g + 8][32 + t * 8 + nib] =
                        e2m1_to_f32(((a_raw[lane][3] >> (4 * nib)) & 0xf) as u8);
                    b_mat[g][t * 8 + nib] =
                        e2m1_to_f32(((b_raw[lane][0] >> (4 * nib)) & 0xf) as u8);
                    b_mat[g][32 + t * 8 + nib] =
                        e2m1_to_f32(((b_raw[lane][1] >> (4 * nib)) & 0xf) as u8);
                }
            }
            let sfa_reg = req_reg(inst, 4)?;
            let (_byte_a, tid_a) = extract_selector_pair(req_op(inst, 5)?, inst.line)?;
            let sfb_reg = req_reg(inst, 6)?;
            let (_byte_b, tid_b) = extract_selector_pair(req_op(inst, 7)?, inst.line)?;
            let mut sfa_words = [0u32; 32];
            let mut sfb_words = [0u32; 32];
            for lane in 0..32 {
                let th = &cta.threads[w_start + lane];
                sfa_words[lane] = ctx.get_u64(th, sfa_reg) as u32;
                sfb_words[lane] = ctx.get_u64(th, sfb_reg) as u32;
            }
            for r in 0..16 {
                let sfa_lane = (r % 8) * 4 + ((tid_a & 1) * 2) + (r / 8);
                for n in 0..8 {
                    let sfb_lane = n * 4 + (tid_b & 3);
                    let mut sum = 0.0f32;
                    for sb in 0..4 {
                        let sa = ue4m3_to_f32(((sfa_words[sfa_lane] >> (8 * sb)) & 0xff) as u8);
                        let sb_v = ue4m3_to_f32(((sfb_words[sfb_lane] >> (8 * sb)) & 0xff) as u8);
                        let mut block_dot = 0.0f32;
                        for kk in (sb * 16)..((sb + 1) * 16) {
                            block_dot += a_mat[r][kk] * b_mat[n][kk];
                        }
                        sum += block_dot * (sa * sb_v);
                    }
                    d_mat[r][n] += sum;
                }
            }
        }
        MmaKind::M16N8K32MxFp8 => {
            let mut a_mat = [[0.0f32; 32]; 16];
            let mut b_mat = [[0.0f32; 32]; 8];
            for lane in 0..32 {
                let g = lane / 4;
                let t = lane % 4;
                for b in 0..4 {
                    a_mat[g][t * 4 + b] = e4m3_to_f32(((a_raw[lane][0] >> (8 * b)) & 0xff) as u8);
                    a_mat[g + 8][t * 4 + b] =
                        e4m3_to_f32(((a_raw[lane][1] >> (8 * b)) & 0xff) as u8);
                    a_mat[g][16 + t * 4 + b] =
                        e4m3_to_f32(((a_raw[lane][2] >> (8 * b)) & 0xff) as u8);
                    a_mat[g + 8][16 + t * 4 + b] =
                        e4m3_to_f32(((a_raw[lane][3] >> (8 * b)) & 0xff) as u8);
                    b_mat[g][t * 4 + b] = e4m3_to_f32(((b_raw[lane][0] >> (8 * b)) & 0xff) as u8);
                    b_mat[g][16 + t * 4 + b] =
                        e4m3_to_f32(((b_raw[lane][1] >> (8 * b)) & 0xff) as u8);
                }
            }
            let sfa_reg = req_reg(inst, 4)?;
            let (byte_a, tid_a) = extract_selector_pair(req_op(inst, 5)?, inst.line)?;
            let sfb_reg = req_reg(inst, 6)?;
            let (byte_b, tid_b) = extract_selector_pair(req_op(inst, 7)?, inst.line)?;
            let mut sfa_words = [0u32; 32];
            let mut sfb_words = [0u32; 32];
            for lane in 0..32 {
                let th = &cta.threads[w_start + lane];
                sfa_words[lane] = ctx.get_u64(th, sfa_reg) as u32;
                sfb_words[lane] = ctx.get_u64(th, sfb_reg) as u32;
            }
            for r in 0..16 {
                let sfa_lane = (r % 8) * 4 + ((tid_a & 1) * 2) + (r / 8);
                let sa = ue8m0_to_f32(((sfa_words[sfa_lane] >> (8 * (byte_a & 3))) & 0xff) as u8);
                for n in 0..8 {
                    let sfb_lane = n * 4 + (tid_b & 3);
                    let sb_v =
                        ue8m0_to_f32(((sfb_words[sfb_lane] >> (8 * (byte_b & 3))) & 0xff) as u8);
                    let mut dot = 0.0f32;
                    for kk in 0..32 {
                        dot += a_mat[r][kk] * b_mat[n][kk];
                    }
                    d_mat[r][n] += dot * (sa * sb_v);
                }
            }
        }
        MmaKind::M16N8K16Bf16 | MmaKind::M16N8K16F16 => {
            let is_f16 = desc.kind == MmaKind::M16N8K16F16;
            let decode16 = |u: u16| {
                if is_f16 {
                    f16_to_f32(u)
                } else {
                    bf16_to_f32(u)
                }
            };
            let mut a_mat = [[0.0f32; 16]; 16];
            let mut b_mat = [[0.0f32; 16]; 8];
            for lane in 0..32 {
                let g = lane / 4;
                let t = lane % 4;
                a_mat[g][2 * t] = decode16((a_raw[lane][0] & 0xffff) as u16);
                a_mat[g][2 * t + 1] = decode16((a_raw[lane][0] >> 16) as u16);
                a_mat[g + 8][2 * t] = decode16((a_raw[lane][1] & 0xffff) as u16);
                a_mat[g + 8][2 * t + 1] = decode16((a_raw[lane][1] >> 16) as u16);
                a_mat[g][8 + 2 * t] = decode16((a_raw[lane][2] & 0xffff) as u16);
                a_mat[g][8 + 2 * t + 1] = decode16((a_raw[lane][2] >> 16) as u16);
                a_mat[g + 8][8 + 2 * t] = decode16((a_raw[lane][3] & 0xffff) as u16);
                a_mat[g + 8][8 + 2 * t + 1] = decode16((a_raw[lane][3] >> 16) as u16);
                b_mat[g][2 * t] = decode16((b_raw[lane][0] & 0xffff) as u16);
                b_mat[g][2 * t + 1] = decode16((b_raw[lane][0] >> 16) as u16);
                b_mat[g][8 + 2 * t] = decode16((b_raw[lane][1] & 0xffff) as u16);
                b_mat[g][8 + 2 * t + 1] = decode16((b_raw[lane][1] >> 16) as u16);
            }
            for r in 0..16 {
                for n in 0..8 {
                    let mut dot = 0.0f32;
                    for kk in 0..16 {
                        dot += a_mat[r][kk] * b_mat[n][kk];
                    }
                    d_mat[r][n] += dot;
                }
            }
        }
    }

    for lane in 0..32 {
        let g = lane / 4;
        let t = lane % 4;
        let th = &mut cta.threads[w_start + lane];
        th.set_f32(&d_regs[0], d_mat[g][2 * t]);
        th.set_f32(&d_regs[1], d_mat[g][2 * t + 1]);
        th.set_f32(&d_regs[2], d_mat[g + 8][2 * t]);
        th.set_f32(&d_regs[3], d_mat[g + 8][2 * t + 1]);
    }
    Ok(())
}

fn execute_scalar_inst(
    inst: &PtxInst,
    ctas: &mut [CtaState],
    c_idx: usize,
    tidx: usize,
    gmem: &mut GlobalMemory,
    ctx: &ExecCtx<'_>,
) -> Result<bool, SimError> {
    match inst.opcode.as_str() {
        "ret" | "exit" => {
            ctas[c_idx].threads[tidx].done = true;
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
            ctas[c_idx].threads[tidx].pc = target_pc;
            return Ok(true);
        }
        "griddepcontrol" => {
            if inst.has_modifier("wait") {
                ctas[c_idx].threads[tidx].pdl_waited = true;
            }
        }
        "fence" => {}
        "barrier" if inst.has_modifier("cluster") && inst.has_modifier("arrive") => {}
        "mov" => {
            let dst_op = req_op(inst, 0)?;
            let src_op = req_op(inst, 1)?;
            let val = ctx.eval_u64(src_op, &ctas[c_idx].threads[tidx], inst.line)?;
            match dst_op {
                Operand::Reg(dst) => ctas[c_idx].threads[tidx].set_u64(dst, val),
                Operand::Tuple(regs) if regs.len() == 2 => {
                    if let Operand::Reg(r0) = &regs[0] {
                        ctas[c_idx].threads[tidx].set_u64(r0, val & 0xffff_ffff);
                    }
                    if let Operand::Reg(r1) = &regs[1] {
                        ctas[c_idx].threads[tidx].set_u64(r1, val >> 32);
                    }
                }
                _ => {
                    return Err(SimError {
                        line: inst.line,
                        kind: SimErrorKind::InvalidOperand,
                        message: format!("unsupported mov destination `{dst_op}`"),
                    });
                }
            }
        }
        "cvta" => {
            let dst = req_reg(inst, 0)?.to_string();
            let val = ctx.eval_u64(req_op(inst, 1)?, &ctas[c_idx].threads[tidx], inst.line)?;
            ctas[c_idx].threads[tidx].set_u64(&dst, val);
        }
        "mapa" => {
            let dst = req_reg(inst, 0)?.to_string();
            let src = ctx.eval_u64(req_op(inst, 1)?, &ctas[c_idx].threads[tidx], inst.line)? as u32;
            let target_rank =
                ctx.eval_u64(req_op(inst, 2)?, &ctas[c_idx].threads[tidx], inst.line)? as u32;
            if (target_rank as usize) >= ctas.len() {
                return Err(SimError {
                    line: inst.line,
                    kind: SimErrorKind::SharedOob,
                    message: format!(
                        "mapa target rank {target_rank} >= cluster size {}",
                        ctas.len()
                    ),
                });
            }
            let encoded = target_rank
                .saturating_mul(CLUSTER_SMEM_STRIDE)
                .saturating_add(src % CLUSTER_SMEM_STRIDE);
            ctas[c_idx].threads[tidx].set_u64(&dst, u64::from(encoded));
        }
        "ld" => {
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
                ctas[c_idx].threads[tidx].set_u64(&dst, val.wrapping_add(*offset as u64));
            } else if inst.has_modifier("global") {
                let elem_bytes = ptx_elem_bytes(inst).unwrap_or(4) as usize;
                let vec_len = ptx_vec_len(inst) as usize;
                let total = elem_bytes * vec_len;
                let addr =
                    ctx.eval_mem_addr(req_op(inst, 1)?, &ctas[c_idx].threads[tidx], inst.line)?;
                let waited = ctas[c_idx].threads[tidx].pdl_waited;
                let bytes = gmem.read_bytes(addr, total, waited, inst.line)?;
                write_loaded_operand(
                    req_op(inst, 0)?,
                    &bytes,
                    elem_bytes,
                    &mut ctas[c_idx].threads[tidx],
                );
            } else if inst
                .modifiers
                .iter()
                .any(|m| m == "shared" || m.starts_with("shared::"))
            {
                let elem_bytes = ptx_elem_bytes(inst).unwrap_or(4) as usize;
                let vec_len = ptx_vec_len(inst) as usize;
                let total = elem_bytes * vec_len;
                let raw_addr =
                    ctx.eval_mem_addr(req_op(inst, 1)?, &ctas[c_idx].threads[tidx], inst.line)?
                        as u32;
                let (target_cta, off) = decode_smem_addr(
                    raw_addr,
                    c_idx,
                    ctas.len(),
                    inst.has_modifier("shared::cluster"),
                    inst.line,
                )?;
                let smem = &ctas[target_cta].smem;
                let bytes = smem
                    .get(off..off.saturating_add(total))
                    .ok_or_else(|| SimError {
                        line: inst.line,
                        kind: SimErrorKind::SharedOob,
                        message: format!(
                            "shared load OOB [{off}..{}) > {}",
                            off + total,
                            smem.len()
                        ),
                    })?
                    .to_vec();
                write_loaded_operand(
                    req_op(inst, 0)?,
                    &bytes,
                    elem_bytes,
                    &mut ctas[c_idx].threads[tidx],
                );
            } else {
                return Err(SimError {
                    line: inst.line,
                    kind: SimErrorKind::UnsupportedInstruction,
                    message: format!("unsupported ld space `{}`", inst.full_mnemonic()),
                });
            }
        }
        "st" => {
            let elem_bytes = ptx_elem_bytes(inst).unwrap_or(4) as usize;
            let vec_len = ptx_vec_len(inst) as usize;
            let bytes = read_store_operand(
                req_op(inst, 1)?,
                elem_bytes,
                vec_len,
                &ctas[c_idx].threads[tidx],
                ctx,
                inst.line,
            )?;
            if inst.has_modifier("global") {
                let addr =
                    ctx.eval_mem_addr(req_op(inst, 0)?, &ctas[c_idx].threads[tidx], inst.line)?;
                gmem.write_bytes(addr, &bytes, inst.line)?;
            } else if inst
                .modifiers
                .iter()
                .any(|m| m == "shared" || m.starts_with("shared::"))
            {
                let raw_addr =
                    ctx.eval_mem_addr(req_op(inst, 0)?, &ctas[c_idx].threads[tidx], inst.line)?
                        as u32;
                let is_cluster = inst.has_modifier("shared::cluster");
                let (target_cta, off) =
                    decode_smem_addr(raw_addr, c_idx, ctas.len(), is_cluster, inst.line)?;
                let smem_len = ctas[target_cta].smem.len();
                let dst = ctas[target_cta]
                    .smem
                    .get_mut(off..off.saturating_add(bytes.len()))
                    .ok_or_else(|| SimError {
                        line: inst.line,
                        kind: SimErrorKind::SharedOob,
                        message: format!(
                            "shared store OOB [{off}..{}) > {smem_len}",
                            off + bytes.len()
                        ),
                    })?;
                dst.copy_from_slice(&bytes);
                if inst.has_modifier("async") && inst.operands.len() >= 3 {
                    let mb_raw =
                        ctx.eval_mem_addr(req_op(inst, 2)?, &ctas[c_idx].threads[tidx], inst.line)?
                            as u32;
                    let (mb_cta, mb_off) =
                        decode_smem_addr(mb_raw, c_idx, ctas.len(), is_cluster, inst.line)?;
                    let mb = ctas[mb_cta].mbarriers.entry(mb_off).or_default();
                    mb.completed_tx = mb.completed_tx.saturating_add(bytes.len() as u32);
                    mb.maybe_complete_phase();
                }
            } else {
                return Err(SimError {
                    line: inst.line,
                    kind: SimErrorKind::UnsupportedInstruction,
                    message: format!("unsupported st space `{}`", inst.full_mnemonic()),
                });
            }
        }
        "cp" if inst.has_modifier("async") => {
            if inst.has_modifier("commit_group") {
                let grp = std::mem::take(&mut ctas[c_idx].threads[tidx].open_cp);
                if !grp.is_empty() {
                    ctas[c_idx].threads[tidx].cp_fifo.push(grp);
                }
            } else if inst.has_modifier("wait_group") || inst.has_modifier("wait_all") {
                let keep = if inst.has_modifier("wait_all") {
                    0usize
                } else {
                    ctx.eval_u64(req_op(inst, 0)?, &ctas[c_idx].threads[tidx], inst.line)? as usize
                };
                while ctas[c_idx].threads[tidx].cp_fifo.len() > keep {
                    let grp = ctas[c_idx].threads[tidx].cp_fifo.remove(0);
                    for cp in grp {
                        let dst = ctas[c_idx]
                            .smem
                            .get_mut(cp.dst_smem..cp.dst_smem.saturating_add(cp.data.len()))
                            .ok_or_else(|| SimError {
                                line: inst.line,
                                kind: SimErrorKind::SharedOob,
                                message: "cp.async dst smem OOB".to_string(),
                            })?;
                        dst.copy_from_slice(&cp.data);
                    }
                }
            } else {
                let dst =
                    ctx.eval_mem_addr(req_op(inst, 0)?, &ctas[c_idx].threads[tidx], inst.line)?
                        as usize;
                let src =
                    ctx.eval_mem_addr(req_op(inst, 1)?, &ctas[c_idx].threads[tidx], inst.line)?;
                let cp_size =
                    ctx.eval_u64(req_op(inst, 2)?, &ctas[c_idx].threads[tidx], inst.line)? as usize;
                let src_size = match inst.operands.get(3) {
                    Some(o) => ctx.eval_u64(o, &ctas[c_idx].threads[tidx], inst.line)? as usize,
                    None => cp_size,
                };
                let mut data = vec![0u8; cp_size];
                if src_size > 0 {
                    let waited = ctas[c_idx].threads[tidx].pdl_waited;
                    let loaded = gmem.read_bytes(src, src_size.min(cp_size), waited, inst.line)?;
                    data[..loaded.len()].copy_from_slice(&loaded);
                }
                ctas[c_idx].threads[tidx].open_cp.push(PendingCopy {
                    dst_smem: dst,
                    data,
                });
            }
        }
        "mbarrier" => {
            if inst.has_modifier("init") {
                let mb_off =
                    ctx.eval_mem_addr(req_op(inst, 0)?, &ctas[c_idx].threads[tidx], inst.line)?
                        as usize;
                let arrive_cnt =
                    ctx.eval_u64(req_op(inst, 1)?, &ctas[c_idx].threads[tidx], inst.line)?;
                if arrive_cnt != 1 {
                    return Err(SimError {
                        line: inst.line,
                        kind: SimErrorKind::MbarrierProtocol,
                        message: format!(
                            "canonical mbarrier.init expects arrive count 1, got {arrive_cnt}"
                        ),
                    });
                }
                ctas[c_idx].mbarriers.insert(
                    mb_off,
                    MbarrierObj {
                        initialized: true,
                        completed_phases: 0,
                        phase_armed: false,
                        expected_tx: 0,
                        completed_tx: 0,
                    },
                );
            } else if inst.has_modifier("arrive") && inst.has_modifier("expect_tx") {
                let mb_off =
                    ctx.eval_mem_addr(req_op(inst, 1)?, &ctas[c_idx].threads[tidx], inst.line)?
                        as usize;
                let tx =
                    ctx.eval_u64(req_op(inst, 2)?, &ctas[c_idx].threads[tidx], inst.line)? as u32;
                let mb = ctas[c_idx]
                    .mbarriers
                    .get_mut(&mb_off)
                    .ok_or_else(|| SimError {
                        line: inst.line,
                        kind: SimErrorKind::MbarrierProtocol,
                        message: "mbarrier.arrive.expect_tx on uninitialized barrier".to_string(),
                    })?;
                mb.expected_tx = mb.expected_tx.saturating_add(tx);
                mb.phase_armed = true;
                mb.maybe_complete_phase();
            } else if inst.has_modifier("try_wait") {
                let pred_dst = req_reg(inst, 0)?.to_string();
                let mb_off =
                    ctx.eval_mem_addr(req_op(inst, 1)?, &ctas[c_idx].threads[tidx], inst.line)?
                        as usize;
                let want_parity =
                    (ctx.eval_u64(req_op(inst, 2)?, &ctas[c_idx].threads[tidx], inst.line)? & 1)
                        as u8;
                let ready = match ctas[c_idx].mbarriers.get(&mb_off) {
                    Some(mb) if mb.initialized && mb.completed_phases > 0 => {
                        (((mb.completed_phases - 1) & 1) as u8) == want_parity
                    }
                    _ => false,
                };
                ctas[c_idx].threads[tidx].preds.insert(pred_dst, ready);
            } else {
                return Err(SimError {
                    line: inst.line,
                    kind: SimErrorKind::UnsupportedInstruction,
                    message: format!("unsupported mbarrier `{}`", inst.full_mnemonic()),
                });
            }
        }
        "add" | "sub" | "mul" | "div" | "rem" | "and" | "or" | "xor" | "shl" | "shr" | "min"
        | "max" => {
            execute_alu_bin(inst, &mut ctas[c_idx].threads[tidx], ctx)?;
        }
        "not" => {
            let dst = req_reg(inst, 0)?.to_string();
            let th = &mut ctas[c_idx].threads[tidx];
            if inst.has_modifier("pred") {
                let p = eval_pred_op(req_op(inst, 1)?, th, inst.line)?;
                th.preds.insert(dst, !p);
            } else {
                let v = ctx.eval_u64(req_op(inst, 1)?, th, inst.line)?;
                th.set_u64(&dst, !v);
            }
        }
        "mad" | "fma" => {
            execute_fma_mad(inst, &mut ctas[c_idx].threads[tidx], ctx)?;
        }
        "setp" => {
            execute_setp(inst, &mut ctas[c_idx].threads[tidx], ctx)?;
        }
        "selp" => {
            let dst = req_reg(inst, 0)?.to_string();
            let th = &mut ctas[c_idx].threads[tidx];
            let a = ctx.eval_u64(req_op(inst, 1)?, th, inst.line)?;
            let b = ctx.eval_u64(req_op(inst, 2)?, th, inst.line)?;
            let p = eval_pred_op(req_op(inst, 3)?, th, inst.line)?;
            th.set_u64(&dst, if p { a } else { b });
        }
        "cvt" => {
            execute_cvt(inst, &mut ctas[c_idx].threads[tidx], ctx)?;
        }
        "rsqrt" => {
            let dst = req_reg(inst, 0)?.to_string();
            let x = ctx.eval_f32(req_op(inst, 1)?, &ctas[c_idx].threads[tidx], inst.line)?;
            ctas[c_idx].threads[tidx].set_f32(&dst, 1.0f32 / x.sqrt());
        }
        "sqrt" => {
            let dst = req_reg(inst, 0)?.to_string();
            let x = ctx.eval_f32(req_op(inst, 1)?, &ctas[c_idx].threads[tidx], inst.line)?;
            ctas[c_idx].threads[tidx].set_f32(&dst, x.sqrt());
        }
        "rcp" => {
            let dst = req_reg(inst, 0)?.to_string();
            let x = ctx.eval_f32(req_op(inst, 1)?, &ctas[c_idx].threads[tidx], inst.line)?;
            ctas[c_idx].threads[tidx].set_f32(&dst, 1.0f32 / x);
        }
        "ex2" => {
            let dst = req_reg(inst, 0)?.to_string();
            let x = ctx.eval_f32(req_op(inst, 1)?, &ctas[c_idx].threads[tidx], inst.line)?;
            ctas[c_idx].threads[tidx].set_f32(&dst, x.exp2());
        }
        "tanh" => {
            let dst = req_reg(inst, 0)?.to_string();
            let x = ctx.eval_f32(req_op(inst, 1)?, &ctas[c_idx].threads[tidx], inst.line)?;
            ctas[c_idx].threads[tidx].set_f32(&dst, x.tanh());
        }
        "neg" => {
            let dst = req_reg(inst, 0)?.to_string();
            let th = &mut ctas[c_idx].threads[tidx];
            if inst.has_modifier("f32") {
                let x = ctx.eval_f32(req_op(inst, 1)?, th, inst.line)?;
                th.set_f32(&dst, -x);
            } else {
                let x = ctx.eval_u64(req_op(inst, 1)?, th, inst.line)? as i64;
                th.set_u64(&dst, x.wrapping_neg() as u64);
            }
        }
        "abs" => {
            let dst = req_reg(inst, 0)?.to_string();
            let th = &mut ctas[c_idx].threads[tidx];
            if inst.has_modifier("f32") {
                let x = ctx.eval_f32(req_op(inst, 1)?, th, inst.line)?;
                th.set_f32(&dst, x.abs());
            } else if inst.has_modifier("s32") {
                let x = ctx.eval_u64(req_op(inst, 1)?, th, inst.line)? as i32;
                th.set_u64(&dst, u64::from(x.wrapping_abs() as u32));
            } else if inst.has_modifier("s64") {
                let x = ctx.eval_u64(req_op(inst, 1)?, th, inst.line)? as i64;
                th.set_u64(&dst, x.wrapping_abs() as u64);
            } else {
                return Err(SimError {
                    line: inst.line,
                    kind: SimErrorKind::UnsupportedInstruction,
                    message: format!("unsupported abs variant `{}`", inst.full_mnemonic()),
                });
            }
        }
        "prmt" => {
            let dst = req_reg(inst, 0)?.to_string();
            let th = &mut ctas[c_idx].threads[tidx];
            let a = ctx.eval_u64(req_op(inst, 1)?, th, inst.line)? as u32;
            let b = ctx.eval_u64(req_op(inst, 2)?, th, inst.line)? as u32;
            let sel = ctx.eval_u64(req_op(inst, 3)?, th, inst.line)? as u32;
            let src_bytes: [u8; 8] = [
                (a & 0xff) as u8,
                ((a >> 8) & 0xff) as u8,
                ((a >> 16) & 0xff) as u8,
                ((a >> 24) & 0xff) as u8,
                (b & 0xff) as u8,
                ((b >> 8) & 0xff) as u8,
                ((b >> 16) & 0xff) as u8,
                ((b >> 24) & 0xff) as u8,
            ];
            let mut out = 0u32;
            for i in 0..4 {
                let s = ((sel >> (4 * i)) & 0x7) as usize;
                out |= u32::from(src_bytes[s]) << (8 * i);
            }
            th.set_u64(&dst, u64::from(out));
        }
        _ => {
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
    Ok(false)
}

fn eval_pred_op(op: &Operand, t: &ThreadState, line: u32) -> Result<bool, SimError> {
    match op {
        Operand::Reg(pr) => Ok(t.preds.get(pr).copied().unwrap_or(false)),
        Operand::ImmInt(v) => Ok(*v != 0),
        other => Err(SimError {
            line,
            kind: SimErrorKind::InvalidOperand,
            message: format!("expected predicate operand, got `{other}`"),
        }),
    }
}

fn write_loaded_operand(op: &Operand, bytes: &[u8], elem_bytes: usize, t: &mut ThreadState) {
    let regs: Vec<&str> = match op {
        Operand::Reg(r) => vec![r.as_str()],
        Operand::Tuple(v) => v
            .iter()
            .filter_map(|o| {
                if let Operand::Reg(r) = o {
                    Some(r.as_str())
                } else {
                    None
                }
            })
            .collect(),
        _ => Vec::new(),
    };
    for (i, r) in regs.iter().enumerate() {
        let mut buf = [0u8; 8];
        let start = i * elem_bytes;
        let len = elem_bytes.min(bytes.len().saturating_sub(start)).min(8);
        if let Some(src) = bytes.get(start..start + len) {
            buf[..len].copy_from_slice(src);
        }
        t.set_u64(r, u64::from_le_bytes(buf));
    }
}

fn read_store_operand(
    op: &Operand,
    elem_bytes: usize,
    vec_len: usize,
    t: &ThreadState,
    ctx: &ExecCtx<'_>,
    line: u32,
) -> Result<Vec<u8>, SimError> {
    let mut out = Vec::with_capacity(elem_bytes * vec_len);
    let items: Vec<&Operand> = match op {
        Operand::Tuple(v) => v.iter().collect(),
        single => vec![single],
    };
    for item in items.into_iter().take(vec_len) {
        let val = ctx.eval_u64(item, t, line)?;
        let le = val.to_le_bytes();
        out.extend_from_slice(&le[..elem_bytes.min(8)]);
    }
    Ok(out)
}

fn execute_alu_bin(inst: &PtxInst, t: &mut ThreadState, ctx: &ExecCtx<'_>) -> Result<(), SimError> {
    let dst = req_reg(inst, 0)?.to_string();
    if inst.has_modifier("pred") {
        let a = eval_pred_op(req_op(inst, 1)?, t, inst.line)?;
        let b = eval_pred_op(req_op(inst, 2)?, t, inst.line)?;
        let res = match inst.opcode.as_str() {
            "and" => a && b,
            "or" => a || b,
            "xor" => a ^ b,
            _ => {
                return Err(SimError {
                    line: inst.line,
                    kind: SimErrorKind::UnsupportedInstruction,
                    message: format!("unsupported pred op `{}`", inst.full_mnemonic()),
                });
            }
        };
        t.preds.insert(dst, res);
        return Ok(());
    }
    if inst.has_modifier("f32") {
        let a = ctx.eval_f32(req_op(inst, 1)?, t, inst.line)?;
        let b = ctx.eval_f32(req_op(inst, 2)?, t, inst.line)?;
        let res = match inst.opcode.as_str() {
            "add" => a + b,
            "sub" => a - b,
            "mul" => a * b,
            "div" => a / b,
            "max" => a.max(b),
            "min" => a.min(b),
            _ => {
                return Err(SimError {
                    line: inst.line,
                    kind: SimErrorKind::UnsupportedInstruction,
                    message: format!("unsupported f32 ALU `{}`", inst.full_mnemonic()),
                });
            }
        };
        t.set_f32(&dst, res);
        return Ok(());
    }
    let a = ctx.eval_u64(req_op(inst, 1)?, t, inst.line)?;
    let b = ctx.eval_u64(req_op(inst, 2)?, t, inst.line)?;
    let is_64 = inst.has_modifier("u64") || inst.has_modifier("s64") || inst.has_modifier("b64");
    let is_signed = inst.has_modifier("s32") || inst.has_modifier("s64");
    let res = if inst.opcode == "mul" && inst.has_modifier("wide") {
        if is_signed {
            i64::from(a as i32).wrapping_mul(i64::from(b as i32)) as u64
        } else {
            u64::from(a as u32).wrapping_mul(u64::from(b as u32))
        }
    } else if is_64 {
        match inst.opcode.as_str() {
            "add" => a.wrapping_add(b),
            "sub" => a.wrapping_sub(b),
            "mul" => a.wrapping_mul(b),
            "div" => {
                if b == 0 {
                    0
                } else if is_signed {
                    (a as i64).wrapping_div(b as i64) as u64
                } else {
                    a / b
                }
            }
            "rem" => {
                if b == 0 {
                    0
                } else if is_signed {
                    (a as i64).wrapping_rem(b as i64) as u64
                } else {
                    a % b
                }
            }
            "and" => a & b,
            "or" => a | b,
            "xor" => a ^ b,
            "shl" => a.wrapping_shl(b as u32),
            "shr" => {
                if is_signed {
                    (a as i64).wrapping_shr(b as u32) as u64
                } else {
                    a.wrapping_shr(b as u32)
                }
            }
            "min" => {
                if is_signed {
                    (a as i64).min(b as i64) as u64
                } else {
                    a.min(b)
                }
            }
            "max" => {
                if is_signed {
                    (a as i64).max(b as i64) as u64
                } else {
                    a.max(b)
                }
            }
            _ => 0,
        }
    } else {
        let a32 = a as u32;
        let b32 = b as u32;
        let r32 = match inst.opcode.as_str() {
            "add" => a32.wrapping_add(b32),
            "sub" => a32.wrapping_sub(b32),
            "mul" => a32.wrapping_mul(b32),
            "div" => {
                if b32 == 0 {
                    0
                } else if is_signed {
                    (a32 as i32).wrapping_div(b32 as i32) as u32
                } else {
                    a32 / b32
                }
            }
            "rem" => {
                if b32 == 0 {
                    0
                } else if is_signed {
                    (a32 as i32).wrapping_rem(b32 as i32) as u32
                } else {
                    a32 % b32
                }
            }
            "and" => a32 & b32,
            "or" => a32 | b32,
            "xor" => a32 ^ b32,
            "shl" => a32.wrapping_shl(b32),
            "shr" => {
                if is_signed {
                    (a32 as i32).wrapping_shr(b32) as u32
                } else {
                    a32.wrapping_shr(b32)
                }
            }
            "min" => {
                if is_signed {
                    (a32 as i32).min(b32 as i32) as u32
                } else {
                    a32.min(b32)
                }
            }
            "max" => {
                if is_signed {
                    (a32 as i32).max(b32 as i32) as u32
                } else {
                    a32.max(b32)
                }
            }
            _ => 0,
        };
        u64::from(r32)
    };
    t.set_u64(&dst, res);
    Ok(())
}

fn execute_fma_mad(inst: &PtxInst, t: &mut ThreadState, ctx: &ExecCtx<'_>) -> Result<(), SimError> {
    let dst = req_reg(inst, 0)?.to_string();
    if inst.has_modifier("f32") {
        let a = ctx.eval_f32(req_op(inst, 1)?, t, inst.line)?;
        let b = ctx.eval_f32(req_op(inst, 2)?, t, inst.line)?;
        let c = ctx.eval_f32(req_op(inst, 3)?, t, inst.line)?;
        t.set_f32(&dst, a.mul_add(b, c));
        return Ok(());
    }
    let a = ctx.eval_u64(req_op(inst, 1)?, t, inst.line)?;
    let b = ctx.eval_u64(req_op(inst, 2)?, t, inst.line)?;
    let c = ctx.eval_u64(req_op(inst, 3)?, t, inst.line)?;
    let res = if inst.has_modifier("wide") {
        if inst.has_modifier("s32") {
            i64::from(a as i32)
                .wrapping_mul(i64::from(b as i32))
                .wrapping_add(c as i64) as u64
        } else {
            u64::from(a as u32)
                .wrapping_mul(u64::from(b as u32))
                .wrapping_add(c)
        }
    } else if inst.has_modifier("u64") || inst.has_modifier("s64") {
        a.wrapping_mul(b).wrapping_add(c)
    } else {
        u64::from((a as u32).wrapping_mul(b as u32).wrapping_add(c as u32))
    };
    t.set_u64(&dst, res);
    Ok(())
}

fn execute_setp(inst: &PtxInst, t: &mut ThreadState, ctx: &ExecCtx<'_>) -> Result<(), SimError> {
    let dst = req_reg(inst, 0)?.to_string();
    let cmp = inst.modifiers.first().map(String::as_str).unwrap_or("eq");
    let mut res = if inst.has_modifier("f32") {
        let a = ctx.eval_f32(req_op(inst, 1)?, t, inst.line)?;
        let b = ctx.eval_f32(req_op(inst, 2)?, t, inst.line)?;
        match cmp {
            "eq" => a == b,
            "ne" | "neu" => a != b,
            "lt" => a < b,
            "le" => a <= b,
            "gt" => a > b,
            "ge" => a >= b,
            _ => false,
        }
    } else {
        let a = ctx.eval_u64(req_op(inst, 1)?, t, inst.line)?;
        let b = ctx.eval_u64(req_op(inst, 2)?, t, inst.line)?;
        let is_64 =
            inst.has_modifier("u64") || inst.has_modifier("s64") || inst.has_modifier("b64");
        let is_signed = inst.has_modifier("s32") || inst.has_modifier("s64");
        if is_signed {
            let (sa, sb) = if is_64 {
                (a as i64, b as i64)
            } else {
                (i64::from(a as i32), i64::from(b as i32))
            };
            match cmp {
                "eq" => sa == sb,
                "ne" => sa != sb,
                "lt" => sa < sb,
                "le" => sa <= sb,
                "gt" => sa > sb,
                "ge" => sa >= sb,
                _ => false,
            }
        } else {
            let (ua, ub) = if is_64 {
                (a, b)
            } else {
                (u64::from(a as u32), u64::from(b as u32))
            };
            match cmp {
                "eq" => ua == ub,
                "ne" => ua != ub,
                "lt" | "lo" => ua < ub,
                "le" | "ls" => ua <= ub,
                "gt" | "hi" => ua > ub,
                "ge" | "hs" => ua >= ub,
                _ => false,
            }
        }
    };
    if inst.has_modifier("and") {
        res = res && eval_pred_op(req_op(inst, 3)?, t, inst.line)?;
    } else if inst.has_modifier("or") {
        res = res || eval_pred_op(req_op(inst, 3)?, t, inst.line)?;
    }
    t.preds.insert(dst, res);
    Ok(())
}

fn execute_cvt(inst: &PtxInst, t: &mut ThreadState, ctx: &ExecCtx<'_>) -> Result<(), SimError> {
    let dst = req_reg(inst, 0)?.to_string();
    let src_op = req_op(inst, 1)?;
    let full = inst.full_mnemonic();
    let src_u = ctx.eval_u64(src_op, t, inst.line)?;
    if full.contains("f16x2.e2m1x2") {
        t.set_u64(&dst, u64::from(cvt_e2m1x2_to_f16x2((src_u & 0xff) as u8)));
    } else if full.contains("f16x2.e4m3x2") {
        t.set_u64(
            &dst,
            u64::from(cvt_e4m3x2_to_f16x2((src_u & 0xffff) as u16)),
        );
    } else if full.contains("bf16.f32") {
        let f = ctx.eval_f32(src_op, t, inst.line)?;
        t.set_u64(&dst, u64::from(f32_to_bf16_rn(f)));
    } else if full.contains("f32.bf16") {
        t.set_f32(&dst, bf16_to_f32((src_u & 0xffff) as u16));
    } else if full.contains("f16.f32") {
        let f = ctx.eval_f32(src_op, t, inst.line)?;
        t.set_u64(&dst, u64::from(f32_to_f16_rn(f)));
    } else if full.contains("f32.f16") {
        t.set_f32(&dst, f16_to_f32((src_u & 0xffff) as u16));
    } else if full.contains("f32.u32") {
        t.set_f32(&dst, (src_u as u32) as f32);
    } else if full.contains("f32.s32") {
        t.set_f32(&dst, (src_u as i32) as f32);
    } else if full.contains("u32.f32") {
        let f = ctx.eval_f32(src_op, t, inst.line)?;
        t.set_u64(&dst, u64::from(f.max(0.0) as u32));
    } else if full.contains("s32.f32") {
        let f = ctx.eval_f32(src_op, t, inst.line)?;
        t.set_u64(&dst, u64::from((f as i32) as u32));
    } else if full.contains("u64.u32") {
        t.set_u64(&dst, u64::from(src_u as u32));
    } else if full.contains("s64.s32") {
        t.set_u64(&dst, i64::from(src_u as i32) as u64);
    } else if full.contains("u32.u64") || full.contains("s32.s64") {
        t.set_u64(&dst, u64::from(src_u as u32));
    } else if full.contains("u8.u32") || full.contains("u32.u8") {
        t.set_u64(&dst, src_u & 0xff);
    } else if full.contains("u16.u32") || full.contains("u32.u16") {
        t.set_u64(&dst, src_u & 0xffff);
    } else {
        return Err(SimError {
            line: inst.line,
            kind: SimErrorKind::UnsupportedInstruction,
            message: format!("unsupported cvt conversion `{full}` in simulator"),
        });
    }
    Ok(())
}
