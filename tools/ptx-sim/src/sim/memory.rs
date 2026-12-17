//! Simulator configuration, global/shared memory models, TMA tensor-map resolution,
//! address-space translation, and commutative atomic/reduction execution.

use crate::hw_numerics::{
    bf16_to_f32, bf16x2_binop, f16_to_f32, f16x2_binop, f32_to_bf16_rn, f32_to_f16_rn,
};
use crate::ptx::abi::{ResolvedEntryParam, ResolvedParamTarget, resolve_entry_params};
use crate::ptx::ast::AtomicOp;
use crate::ptx::ast::{
    Operand, PtxDataDecl, PtxEntry, PtxInst, parse_atomic_dtype, parse_commutative_atomic_op,
};
use crate::spec::{LaunchBinding, OpSpec, ParamSpec, ShapeDimExpr, TensorMapOobFill};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use verikernel_spec_model::SwizzleKind;

/// Simulated behavior of an external device transport call.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ExternTransportContract {
    /// Copy from a local pointer to a symmetric buffer on the selected rank.
    PutNbi {
        dst_buf: String,
        dst_rank_arg: usize,
        dst_byte_off_arg: usize,
        src_ptr_arg: usize,
        bytes_arg: usize,
    },
    /// Make all prior remote writes visible before signaling or exiting.
    Quiet,
}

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

/// Simulated launch configuration and concrete memory/parameter image for lockstep multi-GPU execution.
#[derive(Clone, Debug)]
pub struct MultiGpuSimConfig {
    pub smem_bytes: usize,
    pub pdl_enabled: bool,
    pub pdl_dependent_params: BTreeSet<String>,
    /// `OpSpec` buffer name -> full unified `[W, ...]` or `[W*C, ...]` global buffer bytes.
    pub buffers: BTreeMap<String, Vec<u8>>,
    /// `OpSpec` scalar parameter values encoded as raw 64-bit little-endian bits.
    pub scalars: BTreeMap<String, u64>,
    /// Instruction steps per `(rank, cluster)` quantum before rotating to the next rank.
    pub quantum_steps: usize,
    /// Maximum round-robin scheduling rounds before trapping with `StepLimitExceeded` (deadlock detection).
    pub max_rounds: usize,
    /// Optional symbol-keyed RDC external transport contracts (`PutNbi` / `Quiet`).
    pub extern_transports: BTreeMap<String, ExternTransportContract>,
}

impl Default for MultiGpuSimConfig {
    fn default() -> Self {
        Self {
            smem_bytes: 65_536,
            pdl_enabled: false,
            pdl_dependent_params: BTreeSet::new(),
            buffers: BTreeMap::new(),
            scalars: BTreeMap::new(),
            quantum_steps: 64,
            max_rounds: 200_000,
            extern_transports: BTreeMap::new(),
        }
    }
}

/// Persistent cross-launch multi-GPU synchronization state (`Epoch` and `PeerMailbox` / `MulticastCounter`
/// backing arrays retained across consecutive kernel launches, including `u32` rollover tests).
#[derive(Clone, Debug, Default)]
pub struct MultiGpuSimState {
    /// Channel name -> `[W, max_ctas]` `u32` little-endian bytes for per-CTA step epoch counters.
    pub channel_epochs: BTreeMap<String, Vec<u8>>,
    /// Channel name -> `[W, max_ctas * W]` (`PeerMailbox`) or `[W, max_ctas]` (`MulticastCounter`) `u32` bytes.
    pub channel_flags: BTreeMap<String, Vec<u8>>,
}

impl MultiGpuSimState {
    pub fn new() -> Self {
        Self::default()
    }

    /// Initializes a channel's persistent epoch and flag/counter state to `epoch_val` across all
    /// `world_size` ranks and `max_ctas` slots (e.g., `u32::MAX - 2` to verify `2^32` rollover).
    pub fn set_channel_epoch(
        &mut self,
        channel: &str,
        world_size: usize,
        max_ctas: usize,
        is_multicast_counter: bool,
        epoch_val: u32,
    ) {
        let ep_words = world_size.saturating_mul(max_ctas);
        let mut ep_bytes = Vec::with_capacity(ep_words.saturating_mul(4));
        for _ in 0..ep_words {
            ep_bytes.extend_from_slice(&epoch_val.to_le_bytes());
        }
        self.channel_epochs.insert(channel.to_string(), ep_bytes);

        let flag_val = if is_multicast_counter {
            epoch_val.wrapping_mul(world_size as u32)
        } else {
            epoch_val
        };
        let flag_words = if is_multicast_counter {
            world_size.saturating_mul(max_ctas)
        } else {
            world_size
                .saturating_mul(max_ctas)
                .saturating_mul(world_size)
        };
        let mut flag_bytes = Vec::with_capacity(flag_words.saturating_mul(4));
        for _ in 0..flag_words {
            flag_bytes.extend_from_slice(&flag_val.to_le_bytes());
        }
        self.channel_flags.insert(channel.to_string(), flag_bytes);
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
const DATA_ADDR_BASE: u64 = 1u64 << 44;
const INTERNAL_ADDR_BASE: u64 = 1u64 << 45;
pub(super) const MULTICAST_ADDR_BASE: u64 = 1u64 << 46;
/// Distinct generic-space base carved for CTA shared memory (`cvta.shared` / `cvta.to.shared`).
pub(super) const SMEM_GENERIC_BASE: u64 = 0x0001_0000_0000_0000;
/// Generic-space base for cluster-remapped shared memory (`mapa.u64` on generic shared pointer).
pub(super) const SMEM_CLUSTER_GENERIC_BASE: u64 = 0x0001_4000_0000_0000;
/// Synthetic raw `.param`-space base for un-converted `CUtensorMap` parameters (must pass through `cvta.param.u64`).
pub(super) const TMAP_PARAM_RAW_BASE: u64 = 0x0001_8000_0000_0000;
/// Synthetic generic-space descriptor handle base for `cvta.param.u64`-converted `CUtensorMap` parameters.
pub(super) const TMAP_HANDLE_BASE: u64 = 0x0002_0000_0000_0000;
pub(super) const CLUSTER_SMEM_STRIDE: u32 = 1u32 << 24;

/// Concrete `CUtensorMap` descriptor bound to a PTX TMA parameter during simulation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SimTensorMap {
    /// Key into `SimConfig.buffers` naming the backing global buffer.
    pub buf_name: String,
    pub elem_bytes: u32,
    /// Innermost-first global tensor dimensions (rank `1..=5`).
    pub dims: Vec<usize>,
    /// Innermost-first tile box dimensions (rank `1..=5`).
    pub box_dims: Vec<usize>,
    /// Innermost-first element traversal strides (same rank as `dims`, defaults to `1`s).
    pub elem_strides: Vec<usize>,
    pub swizzle: SwizzleKind,
    pub oob_zero_fill: bool,
}

#[derive(Clone, Debug)]
pub(super) struct ResolvedTensorMap {
    pub(super) buf_idx: usize,
    pub(super) elem_bytes: usize,
    pub(super) dims: Vec<usize>,
    pub(super) box_dims: Vec<usize>,
    pub(super) elem_strides: Vec<usize>,
    pub(super) swizzle: SwizzleKind,
    pub(super) oob_zero_fill: bool,
}

/// Applies the exact involutive `sm_120` TMA / `ldmatrix` `Swizzle<B, 4, 3>` 16-byte atom XOR
/// byte mapping (`Xor32B`: `B=1`, `Xor64B`: `B=2`, `Xor128B`: `B=3`, `Linear`: identity).
pub(crate) fn apply_tma_swizzle(byte_off: usize, swizzle: SwizzleKind) -> usize {
    let mask = match swizzle {
        SwizzleKind::Linear | SwizzleKind::Pad16B => return byte_off,
        SwizzleKind::Xor32B => 1usize,
        SwizzleKind::Xor64B => 3usize,
        SwizzleKind::Xor128B => 7usize,
    };
    let row_in_atom = (byte_off >> 7) & mask;
    byte_off ^ (row_in_atom << 4)
}

/// Builds PTX-parameter-keyed `SimTensorMap` descriptors from `launch.tensor_maps` via
/// `resolve_entry_params` and concrete dimension sizes.
pub fn build_sim_tensor_maps(
    entry: &PtxEntry,
    spec: &OpSpec,
    launch: &LaunchBinding,
    dims: &BTreeMap<String, usize>,
) -> Result<BTreeMap<String, SimTensorMap>, SimError> {
    let resolved = resolve_entry_params(entry, spec, launch).map_err(|e| SimError {
        line: e.line,
        kind: SimErrorKind::InvalidOperand,
        message: e.message,
    })?;
    tensor_maps_for_params(&resolved, spec, launch, dims)
}

pub(super) fn tensor_maps_for_params(
    resolved: &[ResolvedEntryParam],
    spec: &OpSpec,
    launch: &LaunchBinding,
    dims: &BTreeMap<String, usize>,
) -> Result<BTreeMap<String, SimTensorMap>, SimError> {
    let mut out = BTreeMap::new();
    for rp in resolved {
        let ResolvedParamTarget::TensorMap { spec_idx, map_name } = &rp.target else {
            continue;
        };
        let tmap = launch.tensor_maps.get(map_name).ok_or_else(|| SimError {
            line: 1,
            kind: SimErrorKind::InvalidOperand,
            message: format!("missing launch.tensor_maps entry `{map_name}`"),
        })?;
        let ParamSpec::Buffer {
            name: buf_name,
            dtype,
            shape,
            ..
        } = &spec.params[*spec_idx]
        else {
            return Err(SimError {
                line: 1,
                kind: SimErrorKind::InvalidOperand,
                message: format!("tensor map `{map_name}` target param {spec_idx} is not a buffer"),
            });
        };
        // Innermost axis first (reversed `OpSpec` shape).
        let mut full_dims = dims.clone();
        for (dname, bound) in &spec.dims {
            if let Some(eq_v) = bound.eq {
                full_dims.entry(dname.clone()).or_insert(eq_v as usize);
            }
        }
        let mut concrete_dims = Vec::with_capacity(shape.len());
        for tok in shape.iter().rev() {
            let trimmed = tok.trim();
            let v = ShapeDimExpr::parse(trimmed)
                .and_then(|e| e.eval(&full_dims))
                .map_err(|msg| SimError {
                    line: 1,
                    kind: SimErrorKind::InvalidOperand,
                    message: format!(
                        "tensor map `{map_name}` buffer `{buf_name}` dimension `{trimmed}` has no concrete value ({msg})"
                    ),
                })?;
            concrete_dims.push(v);
        }
        let geom = tmap
            .validate_tile_geometry(map_name, concrete_dims.len(), dtype.elem_bytes())
            .map_err(|message| SimError {
                line: 1,
                kind: SimErrorKind::InvalidOperand,
                message,
            })?;
        out.insert(
            rp.ptx_name.clone(),
            SimTensorMap {
                buf_name: buf_name.clone(),
                elem_bytes: geom.elem_bytes,
                dims: concrete_dims,
                box_dims: geom.box_dims.into_iter().map(|d| d as usize).collect(),
                elem_strides: geom.elem_strides.into_iter().map(|s| s as usize).collect(),
                swizzle: tmap.swizzle.to_core_swizzle(),
                oob_zero_fill: matches!(tmap.oob_fill, TensorMapOobFill::Zero),
            },
        );
    }
    Ok(out)
}

pub(super) struct GlobalRegion {
    base: u64,
    pub(super) name: String,
    pub(super) data: Vec<u8>,
    pub(super) pdl_dep: bool,
    pub(super) read_only: bool,
    is_user_buf: bool,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct MulticastMapping {
    pub(super) base: u64,
    pub(super) region_idx: usize,
    pub(super) world_size: usize,
    pub(super) slice_bytes: usize,
}

pub(super) struct GlobalMemory {
    pub(super) regions: Vec<GlobalRegion>,
    pub(super) name_to_base: BTreeMap<String, u64>,
    pub(super) name_to_idx: BTreeMap<String, usize>,
    pub(super) data_syms: BTreeMap<String, u64>,
    pub(super) multicasts: Vec<MulticastMapping>,
    next_internal_slot: u64,
}

impl GlobalMemory {
    pub(super) fn from_config(
        cfg: &SimConfig,
        data_decls: &[PtxDataDecl],
    ) -> Result<Self, SimError> {
        let mut regions = Vec::new();
        let mut name_to_base = BTreeMap::new();
        let mut name_to_idx = BTreeMap::new();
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
            let ridx = regions.len();
            name_to_base.insert(name.clone(), base);
            name_to_idx.insert(name.clone(), ridx);
            regions.push(GlobalRegion {
                base,
                name: name.clone(),
                data: bytes.clone(),
                pdl_dep,
                read_only: false,
                is_user_buf: true,
            });
        }
        let mapped_end = BUF_ADDR_BASE.saturating_add((regions.len() as u64) * BUF_ADDR_STRIDE);

        let mut data_syms = BTreeMap::new();
        for (didx, dd) in data_decls.iter().enumerate() {
            let Some(init_bytes) = &dd.init_bytes else {
                return Err(SimError {
                    line: dd.line,
                    kind: SimErrorKind::InvalidOperand,
                    message: format!(
                        "uninitialized module static symbol `{}` is forbidden in simulator",
                        dd.name
                    ),
                });
            };
            if (init_bytes.len() as u64) > BUF_ADDR_STRIDE {
                return Err(SimError {
                    line: dd.line,
                    kind: SimErrorKind::GlobalOob,
                    message: format!(
                        "static data symbol `{}` length {} exceeds per-region address stride",
                        dd.name,
                        init_bytes.len()
                    ),
                });
            }
            let base = DATA_ADDR_BASE + (didx as u64) * BUF_ADDR_STRIDE;
            data_syms.insert(dd.name.clone(), base);
            regions.push(GlobalRegion {
                base,
                name: dd.name.clone(),
                data: init_bytes.clone(),
                pdl_dep: false,
                read_only: true,
                is_user_buf: false,
            });
        }
        let data_end = DATA_ADDR_BASE.saturating_add((data_decls.len() as u64) * BUF_ADDR_STRIDE);

        for (sname, &val) in &cfg.scalars {
            let aliases_buf = !cfg.buffers.is_empty() && val >= BUF_ADDR_BASE && val < mapped_end;
            let aliases_data = !data_decls.is_empty() && val >= DATA_ADDR_BASE && val < data_end;
            if aliases_buf || aliases_data {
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
            name_to_idx,
            data_syms,
            multicasts: Vec::new(),
            next_internal_slot: 0,
        })
    }

    pub(super) fn add_internal_region(
        &mut self,
        name: String,
        data: Vec<u8>,
        read_only: bool,
    ) -> (usize, u64) {
        let base = INTERNAL_ADDR_BASE + self.next_internal_slot * BUF_ADDR_STRIDE;
        self.next_internal_slot += 1;
        let idx = self.regions.len();
        self.regions.push(GlobalRegion {
            base,
            name,
            data,
            pdl_dep: false,
            read_only,
            is_user_buf: false,
        });
        (idx, base)
    }

    pub(super) fn add_multicast(
        &mut self,
        region_idx: usize,
        world_size: usize,
        slice_bytes: usize,
    ) -> u64 {
        let base = MULTICAST_ADDR_BASE + (self.multicasts.len() as u64) * BUF_ADDR_STRIDE;
        self.multicasts.push(MulticastMapping {
            base,
            region_idx,
            world_size,
            slice_bytes,
        });
        base
    }

    pub(super) fn resolve_multicast(
        &self,
        addr: u64,
        line: u32,
    ) -> Result<(MulticastMapping, usize), SimError> {
        for &m in &self.multicasts {
            if addr >= m.base && addr < m.base + BUF_ADDR_STRIDE {
                return Ok((m, (addr - m.base) as usize));
            }
        }
        Err(SimError {
            line,
            kind: SimErrorKind::GlobalOob,
            message: format!("multimem access at non-multicast address 0x{addr:016x}"),
        })
    }

    pub(super) fn resolve_addr(&self, addr: u64, line: u32) -> Result<(usize, usize), SimError> {
        for (idx, reg) in self.regions.iter().enumerate() {
            if addr >= reg.base && addr < reg.base + BUF_ADDR_STRIDE {
                return Ok((idx, (addr - reg.base) as usize));
            }
        }
        Err(SimError {
            line,
            kind: SimErrorKind::GlobalOob,
            message: format!("global access at unmapped address 0x{addr:016x}"),
        })
    }

    pub(super) fn read_bytes_region(
        &self,
        buf_idx: usize,
        off: usize,
        len: usize,
        pdl_waited: bool,
        line: u32,
    ) -> Result<Vec<u8>, SimError> {
        let reg = self.regions.get(buf_idx).ok_or_else(|| SimError {
            line,
            kind: SimErrorKind::GlobalOob,
            message: format!("invalid global buffer index {buf_idx}"),
        })?;
        if reg.pdl_dep && !pdl_waited {
            return Err(SimError {
                line,
                kind: SimErrorKind::PdlReadBeforeWait,
                message: format!(
                    "load from PDL-dependent `{}` before griddepcontrol.wait",
                    reg.name
                ),
            });
        }
        let end = off.checked_add(len).ok_or_else(|| SimError {
            line,
            kind: SimErrorKind::GlobalOob,
            message: format!("global read offset overflow on `{}`", reg.name),
        })?;
        let slice = reg.data.get(off..end).ok_or_else(|| SimError {
            line,
            kind: SimErrorKind::GlobalOob,
            message: format!(
                "global read OOB on `{}`: [{off}..{end}) exceeds {} bytes",
                reg.name,
                reg.data.len()
            ),
        })?;
        Ok(slice.to_vec())
    }

    pub(super) fn write_bytes_region(
        &mut self,
        buf_idx: usize,
        off: usize,
        bytes: &[u8],
        line: u32,
    ) -> Result<(), SimError> {
        let reg = self.regions.get_mut(buf_idx).ok_or_else(|| SimError {
            line,
            kind: SimErrorKind::GlobalOob,
            message: format!("invalid global buffer index {buf_idx}"),
        })?;
        if reg.read_only {
            return Err(SimError {
                line,
                kind: SimErrorKind::GlobalOob,
                message: format!("global write to read-only static symbol `{}`", reg.name),
            });
        }
        let end = off.checked_add(bytes.len()).ok_or_else(|| SimError {
            line,
            kind: SimErrorKind::GlobalOob,
            message: format!("global write offset overflow on `{}`", reg.name),
        })?;
        let total = reg.data.len();
        let dst = reg.data.get_mut(off..end).ok_or_else(|| SimError {
            line,
            kind: SimErrorKind::GlobalOob,
            message: format!(
                "global write OOB on `{}`: [{off}..{end}) exceeds {total} bytes",
                reg.name
            ),
        })?;
        dst.copy_from_slice(bytes);
        Ok(())
    }

    pub(super) fn into_map(self) -> BTreeMap<String, Vec<u8>> {
        self.regions
            .into_iter()
            .filter(|r| r.is_user_buf)
            .map(|r| (r.name, r.data))
            .collect()
    }
}

/// Per-CTA shared-memory byte slab and async-proxy fence tracking state.
pub(super) struct SmemState {
    pub(super) bytes: Vec<u8>,
    pub(super) async_proxy_dirty: bool,
}

impl SmemState {
    pub(super) fn new(size: usize) -> Self {
        Self {
            bytes: vec![0u8; size],
            async_proxy_dirty: false,
        }
    }

    pub(super) fn len(&self) -> usize {
        self.bytes.len()
    }

    pub(super) fn read_slice(
        &self,
        off: usize,
        len: usize,
        label: &str,
        line: u32,
    ) -> Result<&[u8], SimError> {
        let end = off.saturating_add(len);
        self.bytes.get(off..end).ok_or_else(|| SimError {
            line,
            kind: SimErrorKind::SharedOob,
            message: format!("{label} OOB [{off}..{}) > {}", off + len, self.bytes.len()),
        })
    }

    pub(super) fn write_slice(
        &mut self,
        off: usize,
        src: &[u8],
        label: &str,
        mark_dirty: bool,
        line: u32,
    ) -> Result<(), SimError> {
        let smem_len = self.bytes.len();
        let end = off.saturating_add(src.len());
        let dst = self.bytes.get_mut(off..end).ok_or_else(|| SimError {
            line,
            kind: SimErrorKind::SharedOob,
            message: format!("{label} OOB [{off}..{}) > {smem_len}", off + src.len()),
        })?;
        dst.copy_from_slice(src);
        if mark_dirty {
            self.async_proxy_dirty = true;
        }
        Ok(())
    }
}

pub(super) fn req_op(inst: &PtxInst, idx: usize) -> Result<&Operand, SimError> {
    inst.operands.get(idx).ok_or_else(|| SimError {
        line: inst.line,
        kind: SimErrorKind::InvalidOperand,
        message: format!(
            "instruction `{}` missing operand {idx}",
            inst.full_mnemonic()
        ),
    })
}

pub(super) fn req_reg(inst: &PtxInst, idx: usize) -> Result<&str, SimError> {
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

pub(super) fn extract_tuple_regs(op: &Operand) -> Vec<String> {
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

pub(super) fn has_shared_modifier(inst: &PtxInst) -> bool {
    inst.modifiers
        .iter()
        .any(|m| m == "shared" || m.starts_with("shared::"))
}

pub(super) fn eval_smem_addr_u32(addr: u64, line: u32) -> Result<u32, SimError> {
    if (SMEM_CLUSTER_GENERIC_BASE..TMAP_PARAM_RAW_BASE).contains(&addr) {
        let off = addr - SMEM_CLUSTER_GENERIC_BASE;
        u32::try_from(off).map_err(|_| SimError {
            line,
            kind: SimErrorKind::SharedOob,
            message: format!(
                "generic cluster-shared address offset 0x{off:x} exceeds 32-bit shared space"
            ),
        })
    } else if (SMEM_GENERIC_BASE..SMEM_CLUSTER_GENERIC_BASE).contains(&addr) {
        let off = addr - SMEM_GENERIC_BASE;
        u32::try_from(off).map_err(|_| SimError {
            line,
            kind: SimErrorKind::SharedOob,
            message: format!("generic shared address offset 0x{off:x} exceeds 32-bit shared space"),
        })
    } else if addr <= u64::from(u32::MAX) {
        Ok(addr as u32)
    } else {
        Err(SimError {
            line,
            kind: SimErrorKind::SharedOob,
            message: format!("non-shared 64-bit address 0x{addr:016x} passed to shared memory op"),
        })
    }
}

pub(super) fn decode_smem_addr(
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

pub(super) fn eval_cvta(inst: &PtxInst, val: u64) -> Result<u64, SimError> {
    let is_shared = has_shared_modifier(inst);
    let is_global_or_const = inst.has_modifier("global") || inst.has_modifier("const");
    if is_shared {
        if inst.has_modifier("to") {
            if val >= SMEM_GENERIC_BASE {
                Ok(val - SMEM_GENERIC_BASE)
            } else if val < BUF_ADDR_BASE {
                Ok(val & 0xffff_ffff)
            } else {
                Err(SimError {
                    line: inst.line,
                    kind: SimErrorKind::SharedOob,
                    message: format!("cvta.to.shared received non-shared address 0x{val:016x}"),
                })
            }
        } else if val >= SMEM_GENERIC_BASE {
            Ok(val)
        } else if val < BUF_ADDR_BASE {
            Ok(SMEM_GENERIC_BASE.wrapping_add(val))
        } else {
            Err(SimError {
                line: inst.line,
                kind: SimErrorKind::SharedOob,
                message: format!("cvta.shared received non-shared address 0x{val:016x}"),
            })
        }
    } else if is_global_or_const {
        if val >= SMEM_GENERIC_BASE {
            return Err(SimError {
                line: inst.line,
                kind: SimErrorKind::GlobalOob,
                message: format!("cvta global/const received generic shared address 0x{val:016x}"),
            });
        }
        Ok(val)
    } else if inst.has_modifier("param") && !inst.has_modifier("to") {
        if (TMAP_PARAM_RAW_BASE..TMAP_HANDLE_BASE).contains(&val) {
            Ok(TMAP_HANDLE_BASE + (val - TMAP_PARAM_RAW_BASE))
        } else {
            Ok(val)
        }
    } else {
        Ok(val)
    }
}

pub(super) fn eval_mapa(
    src_raw: u64,
    target_rank: u32,
    cluster_len: usize,
    line: u32,
) -> Result<u64, SimError> {
    let src = eval_smem_addr_u32(src_raw, line)?;
    if (target_rank as usize) >= cluster_len {
        return Err(SimError {
            line,
            kind: SimErrorKind::SharedOob,
            message: format!("mapa target rank {target_rank} >= cluster size {cluster_len}"),
        });
    }
    let encoded = target_rank
        .saturating_mul(CLUSTER_SMEM_STRIDE)
        .saturating_add(src % CLUSTER_SMEM_STRIDE);
    if src_raw >= SMEM_GENERIC_BASE {
        Ok(SMEM_CLUSTER_GENERIC_BASE.saturating_add(u64::from(encoded)))
    } else {
        Ok(u64::from(encoded))
    }
}

/// Concrete operands for a single thread's `atom` or `red` memory update.
pub(super) struct AtomicAccess {
    pub(super) addr: u64,
    pub(super) arg_val: u64,
    pub(super) pdl_waited: bool,
    pub(super) cta_idx: usize,
}

fn unsupported_atomic(inst: &PtxInst, dtype: &str) -> SimError {
    SimError {
        line: inst.line,
        kind: SimErrorKind::UnsupportedInstruction,
        message: format!("unsupported {dtype} atomic `{}`", inst.full_mnemonic()),
    }
}

/// Target location and byte width touched by a completed `atom` or `red` operation.
#[derive(Clone, Copy, Debug)]
pub(super) enum AtomicOutcome {
    Shared {
        cta: usize,
        off: usize,
        width: usize,
    },
    Global {
        buf_idx: usize,
        off: usize,
        width: usize,
    },
}

/// Executes a commutative PTX `atom` or `red` instruction against shared or global memory,
/// returning the pre-update value (for `atom` destination writeback) and touched target metadata.
pub(super) fn execute_atomic_or_red(
    inst: &PtxInst,
    access: AtomicAccess,
    smems: &mut [SmemState],
    gmem: &mut GlobalMemory,
) -> Result<(u64, AtomicOutcome), SimError> {
    if inst.has_modifier("cas") || inst.has_modifier("exch") {
        return Err(SimError {
            line: inst.line,
            kind: SimErrorKind::UnsupportedInstruction,
            message: format!(
                "non-commutative atomic `{}` is forbidden in simulator",
                inst.full_mnemonic()
            ),
        });
    }
    let atomic_op = parse_commutative_atomic_op(inst).ok_or_else(|| SimError {
        line: inst.line,
        kind: SimErrorKind::UnsupportedInstruction,
        message: format!("unsupported atomic op `{}`", inst.full_mnemonic()),
    })?;
    let (dtype, width_bytes, dtype_ok) =
        parse_atomic_dtype(inst, atomic_op).ok_or_else(|| SimError {
            line: inst.line,
            kind: SimErrorKind::UnsupportedInstruction,
            message: format!("unsupported atomic dtype in `{}`", inst.full_mnemonic()),
        })?;
    if !dtype_ok {
        return Err(unsupported_atomic(inst, dtype));
    }
    let width = width_bytes as usize;

    let is_shared_mod = has_shared_modifier(inst);
    let is_global_mod = inst.has_modifier("global");
    let target_shared = is_shared_mod || (!is_global_mod && access.addr >= SMEM_GENERIC_BASE);

    enum AtomicTarget {
        Shared { cta: usize, off: usize },
        Global { buf_idx: usize, off: usize },
    }

    let (old_u64, target_loc) = if target_shared {
        let raw_addr = eval_smem_addr_u32(access.addr, inst.line)?;
        let (target_cta, off) = decode_smem_addr(
            raw_addr,
            access.cta_idx,
            smems.len(),
            inst.has_modifier("shared::cluster"),
            inst.line,
        )?;
        let slice = smems[target_cta].read_slice(off, width, "shared atomic", inst.line)?;
        let mut buf = [0u8; 8];
        buf[..width].copy_from_slice(slice);
        (
            u64::from_le_bytes(buf),
            AtomicTarget::Shared {
                cta: target_cta,
                off,
            },
        )
    } else {
        let (buf_idx, off) = gmem.resolve_addr(access.addr, inst.line)?;
        let bytes = gmem.read_bytes_region(buf_idx, off, width, access.pdl_waited, inst.line)?;
        let mut buf = [0u8; 8];
        buf[..width].copy_from_slice(&bytes);
        (
            u64::from_le_bytes(buf),
            AtomicTarget::Global { buf_idx, off },
        )
    };

    let new_u64 = eval_atomic_update(inst, atomic_op, dtype, old_u64, access.arg_val)?;

    let new_le = new_u64.to_le_bytes();
    let outcome = match target_loc {
        AtomicTarget::Shared {
            cta: target_cta,
            off,
        } => {
            if let Some(dst) = smems[target_cta]
                .bytes
                .get_mut(off..off.saturating_add(width))
            {
                dst.copy_from_slice(&new_le[..width]);
            }
            smems[target_cta].async_proxy_dirty = true;
            AtomicOutcome::Shared {
                cta: target_cta,
                off,
                width,
            }
        }
        AtomicTarget::Global { buf_idx, off } => {
            gmem.write_bytes_region(buf_idx, off, &new_le[..width], inst.line)?;
            AtomicOutcome::Global {
                buf_idx,
                off,
                width,
            }
        }
    };

    Ok((old_u64, outcome))
}

fn eval_atomic_update(
    inst: &PtxInst,
    atomic_op: AtomicOp,
    dtype: &str,
    old_u64: u64,
    arg_val: u64,
) -> Result<u64, SimError> {
    let out = match dtype {
        "u32" | "b32" => {
            let old = old_u64 as u32;
            let val = arg_val as u32;
            let r = match atomic_op {
                AtomicOp::Add => old.wrapping_add(val),
                AtomicOp::Min => old.min(val),
                AtomicOp::Max => old.max(val),
                AtomicOp::And => old & val,
                AtomicOp::Or => old | val,
                AtomicOp::Xor => old ^ val,
                AtomicOp::Inc => {
                    if old >= val {
                        0
                    } else {
                        old + 1
                    }
                }
                AtomicOp::Dec => {
                    if old == 0 || old > val {
                        val
                    } else {
                        old - 1
                    }
                }
            };
            u64::from(r)
        }
        "s32" => {
            let old = old_u64 as i32;
            let val = arg_val as i32;
            let r = match atomic_op {
                AtomicOp::Add => old.wrapping_add(val) as u32,
                AtomicOp::Min => old.min(val) as u32,
                AtomicOp::Max => old.max(val) as u32,
                _ => return Err(unsupported_atomic(inst, dtype)),
            };
            u64::from(r)
        }
        "u64" | "b64" => match atomic_op {
            AtomicOp::Add => old_u64.wrapping_add(arg_val),
            AtomicOp::Min => old_u64.min(arg_val),
            AtomicOp::Max => old_u64.max(arg_val),
            AtomicOp::And => old_u64 & arg_val,
            AtomicOp::Or => old_u64 | arg_val,
            AtomicOp::Xor => old_u64 ^ arg_val,
            AtomicOp::Inc | AtomicOp::Dec => {
                return Err(unsupported_atomic(inst, dtype));
            }
        },
        "f32" => {
            let a = f32::from_bits(old_u64 as u32);
            let b = f32::from_bits(arg_val as u32);
            let r = match atomic_op {
                AtomicOp::Add => a + b,
                AtomicOp::Min => a.min(b),
                AtomicOp::Max => a.max(b),
                _ => return Err(unsupported_atomic(inst, dtype)),
            };
            u64::from(r.to_bits())
        }
        "f16" => {
            let a = f16_to_f32((old_u64 & 0xffff) as u16);
            let b = f16_to_f32((arg_val & 0xffff) as u16);
            let r = match atomic_op {
                AtomicOp::Add => a + b,
                AtomicOp::Min => a.min(b),
                AtomicOp::Max => a.max(b),
                _ => return Err(unsupported_atomic(inst, dtype)),
            };
            u64::from(f32_to_f16_rn(r))
        }
        "bf16" => {
            let a = bf16_to_f32((old_u64 & 0xffff) as u16);
            let b = bf16_to_f32((arg_val & 0xffff) as u16);
            let r = match atomic_op {
                AtomicOp::Add => a + b,
                AtomicOp::Min => a.min(b),
                AtomicOp::Max => a.max(b),
                _ => return Err(unsupported_atomic(inst, dtype)),
            };
            u64::from(f32_to_bf16_rn(r))
        }
        "f16x2" => {
            let a = old_u64 as u32;
            let b = arg_val as u32;
            let r = match atomic_op {
                AtomicOp::Add => f16x2_binop(a, b, |x, y| x + y),
                AtomicOp::Min => f16x2_binop(a, b, f32::min),
                AtomicOp::Max => f16x2_binop(a, b, f32::max),
                _ => return Err(unsupported_atomic(inst, dtype)),
            };
            u64::from(r)
        }
        "bf16x2" => {
            let a = old_u64 as u32;
            let b = arg_val as u32;
            let r = match atomic_op {
                AtomicOp::Add => bf16x2_binop(a, b, |x, y| x + y),
                AtomicOp::Min => bf16x2_binop(a, b, f32::min),
                AtomicOp::Max => bf16x2_binop(a, b, f32::max),
                _ => return Err(unsupported_atomic(inst, dtype)),
            };
            u64::from(r)
        }
        _ => return Err(unsupported_atomic(inst, dtype)),
    };
    Ok(out)
}
