//! Compiled flat launch tables, scalar expression evaluator, argument packing buffers,
//! CUDA module/graph RAII owners, and double-buffered host input staging ring.

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::Arc;

use makos_step::{BufferKind, DType, DimExpr, ProgramKind, ScalarConst};

use crate::error::CudaError;
use crate::sys::{
    CUtensorMap, CudaContext, CudaEvent, CudaFunction, CudaGraphExec, CudaStream, DeviceBuffer,
    PinnedHostBuffer,
};

/// Initial pinned host staging slot size for zero-stall `Engine::stage_input*` uploads (64 KiB).
const INITIAL_INPUT_STAGING_BYTES: usize = 64 * 1024;

pub(super) struct CapturedGraph {
    pub(super) exec: CudaGraphExec,
    /// `true` when this graph bucket was captured while CUPTI graph-node callbacks were active.
    pub(super) cupti_attributed: bool,
}

#[derive(Clone)]
pub(super) enum CompiledScalarExpr {
    Const(u64),
    Var(usize),
    Add(Box<CompiledScalarExpr>, Box<CompiledScalarExpr>),
    Mul(Box<CompiledScalarExpr>, Box<CompiledScalarExpr>),
    CeilDiv(Box<CompiledScalarExpr>, u64),
    Clamp {
        expr: Box<CompiledScalarExpr>,
        start: u64,
        len: u64,
    },
}

impl CompiledScalarExpr {
    pub(super) fn compile(expr: &DimExpr, num_vars: usize) -> Result<Self, CudaError> {
        Ok(match expr {
            DimExpr::Const(v) => Self::Const(*v),
            DimExpr::Var(id) => {
                let idx = id.index();
                if idx >= num_vars {
                    return Err(CudaError::verify(
                        format!("vars.{id}"),
                        format!("VarId in 0..{num_vars}"),
                        id.to_string(),
                        "unbound var during graph compilation",
                    ));
                }
                Self::Var(idx)
            }
            DimExpr::Param(p) => {
                return Err(CudaError::verify(
                    format!("param.{p}"),
                    "substituted graph-scoped DimExpr",
                    p.to_string(),
                    "unsubstituted op Param reached CUDA graph compilation",
                ));
            }
            DimExpr::Add(a, b) => Self::Add(
                Box::new(Self::compile(a, num_vars)?),
                Box::new(Self::compile(b, num_vars)?),
            ),
            DimExpr::Mul(a, b) => Self::Mul(
                Box::new(Self::compile(a, num_vars)?),
                Box::new(Self::compile(b, num_vars)?),
            ),
            DimExpr::CeilDiv(inner, d) => {
                Self::CeilDiv(Box::new(Self::compile(inner, num_vars)?), *d)
            }
            DimExpr::Clamp { expr, start, len } => Self::Clamp {
                expr: Box::new(Self::compile(expr, num_vars)?),
                start: *start,
                len: *len,
            },
        })
    }

    pub(super) fn eval(&self, var_vals: &[u64]) -> u64 {
        match self {
            Self::Const(v) => *v,
            Self::Var(idx) => var_vals[*idx],
            Self::Add(a, b) => a.eval(var_vals).saturating_add(b.eval(var_vals)),
            Self::Mul(a, b) => a.eval(var_vals).saturating_mul(b.eval(var_vals)),
            Self::CeilDiv(inner, d) => inner.eval(var_vals).div_ceil(*d),
            Self::Clamp { expr, start, len } => {
                expr.eval(var_vals).saturating_sub(*start).min(*len)
            }
        }
    }
}

#[derive(Clone)]
pub(super) struct CompiledWhen {
    pub(super) expr: CompiledScalarExpr,
    pub(super) min: u64,
    pub(super) max: u64,
}

#[derive(Clone)]
pub(super) enum BasePtrSource {
    /// Permanent fixed device address baked at compile time (Weight, State, Carry, Input, Output, Workspace, Scratch).
    Fixed(u64),
    /// Load-time temporary `Source` buffer resolved only during `ProgramKind::Derive`.
    DeriveSource(String),
}

#[derive(Clone)]
pub(super) struct CompiledPackField {
    pub(super) byte_offset: usize,
    pub(super) width_bytes: usize,
    pub(super) value: Box<CompiledArg>,
}

#[derive(Clone)]
pub(super) enum CompiledArg {
    Pointer {
        base: BasePtrSource,
        call_offset: CompiledScalarExpr,
        launch_offset: CompiledScalarExpr,
    },
    Scalar {
        expr: CompiledScalarExpr,
        width_bytes: usize,
    },
    Const(ScalarConst),
    Pack {
        total_bytes: usize,
        fields: Vec<CompiledPackField>,
    },
    TensorMap(Box<CUtensorMap>),
}

#[derive(Clone)]
pub(super) struct CompiledGemmArg {
    pub(super) base: BasePtrSource,
    pub(super) call_offset: CompiledScalarExpr,
    pub(super) launch_offset: CompiledScalarExpr,
    pub(super) dtype: DType,
}

#[derive(Clone)]
pub(super) enum CompiledLaunchKind {
    Kernel {
        func: CudaFunction,
        grid: [CompiledScalarExpr; 3],
        block: [u32; 3],
        shared_mem: CompiledScalarExpr,
        cluster: Option<[u32; 3]>,
        pdl: bool,
        args: Vec<CompiledArg>,
    },
    CublasLtGemm {
        trans_a: bool,
        trans_b: bool,
        accumulate: bool,
        a: CompiledGemmArg,
        b: CompiledGemmArg,
        d: CompiledGemmArg,
        m: CompiledScalarExpr,
        n: CompiledScalarExpr,
        k: CompiledScalarExpr,
    },
}

#[derive(Clone)]
pub(super) struct CompiledLaunch {
    pub(super) when: Option<CompiledWhen>,
    pub(super) kind: CompiledLaunchKind,
}

#[derive(Clone)]
pub(super) struct CompiledCall {
    pub(super) op_name: String,
    pub(super) lane: usize,
    pub(super) after: Vec<usize>,
    pub(super) launches: Vec<CompiledLaunch>,
}

pub(super) struct CompiledProgram {
    pub(super) name: String,
    pub(super) kind: ProgramKind,
    pub(super) graph_capture: bool,
    /// For `ProgramKind::Init`, whether this program reads any resident `Weight` or `Staging` buffer.
    pub(super) refresh_on_weight_reload: bool,
    /// Indices of `StepGraph::vars` actually referenced by this program (for minimal Graph bucket keys).
    pub(super) used_var_indices: Vec<usize>,
    /// Precomputed per-call flag indicating whether another lane depends on `calls[idx]` via `after`.
    pub(super) cross_lane_dep_targets: Vec<bool>,
    pub(super) calls: Vec<CompiledCall>,
}

pub(super) enum GraphBufferBacking {
    Owned(DeviceBuffer),
    /// Slice inside `LoadedGraph::workspace_arena` assigned by pure-CPU lifetime packing.
    WorkspaceSlice {
        arena_offset: usize,
        size_bytes: usize,
    },
}

pub(super) struct GraphBufferEntry {
    pub(super) name: String,
    pub(super) kind: BufferKind,
    pub(super) backing: GraphBufferBacking,
}

impl GraphBufferEntry {
    pub(super) fn size_bytes(&self) -> usize {
        match &self.backing {
            GraphBufferBacking::Owned(buf) => buf.size_bytes(),
            GraphBufferBacking::WorkspaceSlice { size_bytes, .. } => *size_bytes,
        }
    }

    pub(super) fn device_ptr(&self, workspace_arena: Option<&DeviceBuffer>) -> u64 {
        match &self.backing {
            GraphBufferBacking::Owned(buf) => buf.device_ptr(),
            GraphBufferBacking::WorkspaceSlice { arena_offset, .. } => {
                workspace_arena.map_or(0, |arena| arena.device_ptr() + (*arena_offset as u64))
            }
        }
    }
}

pub(super) struct InputStagingSlot {
    h2d_done: CudaEvent,
    buf: PinnedHostBuffer,
    cursor: usize,
    in_flight: bool,
}

pub(super) struct InputStagingRing {
    slots: [InputStagingSlot; 2],
    active: usize,
}

impl InputStagingRing {
    pub(super) fn new(ctx: Arc<CudaContext>, initial_bytes: usize) -> Result<Self, CudaError> {
        let cap = initial_bytes.max(INITIAL_INPUT_STAGING_BYTES);
        let s0 = InputStagingSlot {
            h2d_done: CudaEvent::new(Arc::clone(&ctx))?,
            buf: PinnedHostBuffer::alloc(Arc::clone(&ctx), cap)?,
            cursor: 0,
            in_flight: false,
        };
        let s1 = InputStagingSlot {
            h2d_done: CudaEvent::new(Arc::clone(&ctx))?,
            buf: PinnedHostBuffer::alloc(ctx, cap)?,
            cursor: 0,
            in_flight: false,
        };
        Ok(Self {
            slots: [s0, s1],
            active: 0,
        })
    }

    pub(super) fn stage_copy(
        &mut self,
        ctx: &Arc<CudaContext>,
        dst_dev_ptr: u64,
        src: &[u8],
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        if src.is_empty() {
            return Ok(());
        }
        let len = src.len();
        let active = self.active;
        if self.slots[active].in_flight {
            self.slots[active].h2d_done.synchronize()?;
            self.slots[active].in_flight = false;
            self.slots[active].cursor = 0;
        }
        if self.slots[active].cursor.saturating_add(len) > self.slots[active].buf.size_bytes() {
            if self.slots[active].cursor > 0 {
                // Flush current slot asynchronously on `stream` and advance to the alternate slot.
                self.slots[active].h2d_done.record(stream)?;
                self.slots[active].in_flight = true;
                self.active ^= 1;
                let next = self.active;
                if self.slots[next].in_flight {
                    self.slots[next].h2d_done.synchronize()?;
                    self.slots[next].in_flight = false;
                }
                self.slots[next].cursor = 0;
            }
            let cur = self.active;
            if len > self.slots[cur].buf.size_bytes() {
                let new_cap = len.max(self.slots[cur].buf.size_bytes().saturating_mul(2));
                self.slots[cur].buf = PinnedHostBuffer::alloc(Arc::clone(ctx), new_cap)?;
            }
        }

        let cur = self.active;
        let offset = self.slots[cur].cursor;
        let staged = &mut self.slots[cur].buf.as_mut_slice()[offset..offset + len];
        staged.copy_from_slice(src);
        stream.copy_pinned_to_dev_ptr_async(
            dst_dev_ptr,
            &self.slots[cur].buf,
            offset,
            len,
            "cuMemcpyHtoDAsync(Engine::stage_input)",
        )?;
        self.slots[cur].cursor = offset + len;
        Ok(())
    }

    pub(super) fn seal_step_uploads(&mut self, stream: &CudaStream) -> Result<(), CudaError> {
        let cur = self.active;
        if self.slots[cur].cursor > 0 {
            self.slots[cur].h2d_done.record(stream)?;
            self.slots[cur].in_flight = true;
            self.active ^= 1;
        }
        Ok(())
    }
}

#[repr(C, align(128))]
pub(super) struct AlignedSlot(pub(super) [u8; 128]);

/// 128-byte-aligned byte storage for `LaunchArg::Pack` structs so embedded 8-byte pointers and
/// 64/128-byte-aligned `CUtensorMap` fields always satisfy CUDA kernel parameter alignment.
pub(super) struct AlignedPackBuf {
    pub(super) slots: Vec<AlignedSlot>,
    total_bytes: usize,
}

impl AlignedPackBuf {
    pub(super) fn new(total_bytes: usize) -> Self {
        let num_slots = total_bytes.max(1).div_ceil(128);
        let mut slots = Vec::with_capacity(num_slots);
        for _ in 0..num_slots {
            slots.push(AlignedSlot([0u8; 128]));
        }
        Self { slots, total_bytes }
    }

    pub(super) fn write_at(&mut self, byte_offset: usize, src: &[u8]) -> Result<(), CudaError> {
        let end = byte_offset.checked_add(src.len()).ok_or_else(|| {
            CudaError::verify(
                "pack.field",
                "in-bounds offset",
                "overflow",
                "pack offset overflow",
            )
        })?;
        if end > self.total_bytes {
            return Err(CudaError::verify(
                "pack.field",
                format!("<= {} bytes", self.total_bytes),
                format!("{byte_offset}..{end}"),
                "packed field write exceeds PackStruct total_bytes",
            ));
        }
        let mut dst_pos = byte_offset;
        let mut src_pos = 0usize;
        while src_pos < src.len() {
            let slot_idx = dst_pos / 128;
            let in_slot = dst_pos % 128;
            let take = (src.len() - src_pos).min(128 - in_slot);
            self.slots[slot_idx].0[in_slot..in_slot + take]
                .copy_from_slice(&src[src_pos..src_pos + take]);
            dst_pos += take;
            src_pos += take;
        }
        Ok(())
    }

    pub(super) fn as_mut_void_ptr(&mut self) -> *mut c_void {
        self.slots.as_mut_ptr() as *mut c_void
    }
}

pub(super) enum ArgValue {
    U64(u64),
    U32(u32),
    U16(u16),
    U8(u8),
    Packed(AlignedPackBuf),
    /// Borrowed pointer into an immutable `CompiledArg::TensorMap(Box<CUtensorMap>)` which is
    /// already 128-byte aligned and outlives the `cuLaunchKernel` call.
    TensorMap(*const CUtensorMap),
}

pub(super) struct ArgStorage {
    values: Vec<ArgValue>,
}

impl ArgStorage {
    pub(super) fn build(
        args: &[CompiledArg],
        var_vals: &[u64],
        derive_sources: &BTreeMap<String, u64>,
    ) -> Result<Self, CudaError> {
        let mut values = Vec::with_capacity(args.len());
        for arg in args {
            match arg {
                CompiledArg::Pointer {
                    base,
                    call_offset,
                    launch_offset,
                } => {
                    let ptr = resolve_base_ptr(base, derive_sources)?
                        .wrapping_add(call_offset.eval(var_vals))
                        .wrapping_add(launch_offset.eval(var_vals));
                    values.push(ArgValue::U64(ptr));
                }
                CompiledArg::Scalar { expr, width_bytes } => {
                    let val = expr.eval(var_vals);
                    match *width_bytes {
                        1 => {
                            let narrow = u8::try_from(val).map_err(|_| {
                                CudaError::caller_api(
                                    "kernel_arg.scalar",
                                    "value in 0..=u8::MAX",
                                    val.to_string(),
                                    "runtime 1-byte scalar kernel argument overflows u8",
                                )
                            })?;
                            values.push(ArgValue::U8(narrow));
                        }
                        2 => {
                            let narrow = u16::try_from(val).map_err(|_| {
                                CudaError::caller_api(
                                    "kernel_arg.scalar",
                                    "value in 0..=u16::MAX",
                                    val.to_string(),
                                    "runtime 2-byte scalar kernel argument overflows u16",
                                )
                            })?;
                            values.push(ArgValue::U16(narrow));
                        }
                        4 => {
                            let narrow = u32::try_from(val).map_err(|_| {
                                CudaError::caller_api(
                                    "kernel_arg.scalar",
                                    "value in 0..=u32::MAX",
                                    val.to_string(),
                                    "runtime 4-byte scalar kernel argument overflows u32",
                                )
                            })?;
                            values.push(ArgValue::U32(narrow));
                        }
                        8 => values.push(ArgValue::U64(val)),
                        other => {
                            return Err(CudaError::verify(
                                "kernel_arg.scalar",
                                "width in {1, 2, 4, 8}",
                                other.to_string(),
                                "unsupported scalar argument width",
                            ));
                        }
                    }
                }
                CompiledArg::Const(val) => {
                    let mut raw = [0u8; 8];
                    match val.write_le_bytes(&mut raw) {
                        1 => values.push(ArgValue::U8(raw[0])),
                        2 => values.push(ArgValue::U16(u16::from_le_bytes([raw[0], raw[1]]))),
                        4 => values.push(ArgValue::U32(u32::from_le_bytes([
                            raw[0], raw[1], raw[2], raw[3],
                        ]))),
                        8 => values.push(ArgValue::U64(u64::from_le_bytes(raw))),
                        other => {
                            return Err(CudaError::verify(
                                "kernel_arg.const",
                                "width in {1, 2, 4, 8}",
                                other.to_string(),
                                "unsupported scalar constant width",
                            ));
                        }
                    }
                }
                CompiledArg::Pack {
                    total_bytes,
                    fields,
                } => {
                    let mut buf = AlignedPackBuf::new(*total_bytes);
                    for field in fields {
                        write_packed_field(
                            &mut buf,
                            field.byte_offset,
                            field.width_bytes,
                            &field.value,
                            var_vals,
                            derive_sources,
                        )?;
                    }
                    values.push(ArgValue::Packed(buf));
                }
                CompiledArg::TensorMap(tm) => {
                    values.push(ArgValue::TensorMap(std::ptr::from_ref(tm.as_ref())));
                }
            }
        }
        Ok(Self { values })
    }

    pub(super) fn kernel_param_ptrs(&mut self) -> Vec<*mut c_void> {
        self.values
            .iter_mut()
            .map(|v| match v {
                ArgValue::U64(x) => (x as *mut u64) as *mut c_void,
                ArgValue::U32(x) => (x as *mut u32) as *mut c_void,
                ArgValue::U16(x) => (x as *mut u16) as *mut c_void,
                ArgValue::U8(x) => (x as *mut u8) as *mut c_void,
                ArgValue::Packed(buf) => buf.as_mut_void_ptr(),
                ArgValue::TensorMap(ptr) => (*ptr) as *mut c_void,
            })
            .collect()
    }
}

pub(super) fn write_packed_field(
    dst: &mut AlignedPackBuf,
    byte_offset: usize,
    width_bytes: usize,
    arg: &CompiledArg,
    var_vals: &[u64],
    derive_sources: &BTreeMap<String, u64>,
) -> Result<(), CudaError> {
    match arg {
        CompiledArg::Pointer {
            base,
            call_offset,
            launch_offset,
        } => {
            if width_bytes != 8 {
                return Err(CudaError::verify(
                    "pack.pointer",
                    "8 bytes",
                    width_bytes.to_string(),
                    "packed pointer field width mismatch",
                ));
            }
            let ptr = resolve_base_ptr(base, derive_sources)?
                .wrapping_add(call_offset.eval(var_vals))
                .wrapping_add(launch_offset.eval(var_vals));
            dst.write_at(byte_offset, &ptr.to_le_bytes())?;
        }
        CompiledArg::Scalar {
            expr,
            width_bytes: scalar_width,
        } => {
            if width_bytes != *scalar_width {
                return Err(CudaError::verify(
                    "pack.scalar",
                    format!("{scalar_width} bytes"),
                    width_bytes.to_string(),
                    "packed scalar field width mismatch",
                ));
            }
            let val = expr.eval(var_vals);
            match *scalar_width {
                1 => {
                    let narrow = u8::try_from(val).map_err(|_| {
                        CudaError::caller_api(
                            "pack.scalar",
                            "value in 0..=u8::MAX",
                            val.to_string(),
                            "runtime packed 1-byte scalar field overflows u8",
                        )
                    })?;
                    dst.write_at(byte_offset, &[narrow])?;
                }
                2 => {
                    let narrow = u16::try_from(val).map_err(|_| {
                        CudaError::caller_api(
                            "pack.scalar",
                            "value in 0..=u16::MAX",
                            val.to_string(),
                            "runtime packed 2-byte scalar field overflows u16",
                        )
                    })?;
                    dst.write_at(byte_offset, &narrow.to_le_bytes())?;
                }
                4 => {
                    let narrow = u32::try_from(val).map_err(|_| {
                        CudaError::caller_api(
                            "pack.scalar",
                            "value in 0..=u32::MAX",
                            val.to_string(),
                            "runtime packed 4-byte scalar field overflows u32",
                        )
                    })?;
                    dst.write_at(byte_offset, &narrow.to_le_bytes())?;
                }
                8 => dst.write_at(byte_offset, &val.to_le_bytes())?,
                other => {
                    return Err(CudaError::verify(
                        "pack.scalar",
                        "width in {1, 2, 4, 8}",
                        other.to_string(),
                        "unsupported packed scalar width",
                    ));
                }
            }
        }
        CompiledArg::Const(val) => {
            let mut raw = [0u8; 8];
            let w = val.write_le_bytes(&mut raw);
            if width_bytes != w {
                return Err(CudaError::verify(
                    "pack.const",
                    format!("{w} bytes"),
                    width_bytes.to_string(),
                    "packed constant field width mismatch",
                ));
            }
            dst.write_at(byte_offset, &raw[..w])?;
        }
        CompiledArg::TensorMap(tm) => {
            if width_bytes != 128 {
                return Err(CudaError::verify(
                    "pack.tensormap",
                    "128 bytes",
                    width_bytes.to_string(),
                    "packed TensorMap field width mismatch",
                ));
            }
            let mut raw = [0u8; 128];
            for (i, &word) in tm.opaque.iter().enumerate() {
                raw[i * 8..(i + 1) * 8].copy_from_slice(&word.to_le_bytes());
            }
            dst.write_at(byte_offset, &raw)?;
        }
        CompiledArg::Pack { .. } => {
            return Err(CudaError::verify(
                "pack.nested",
                "flat packed field",
                "nested Pack",
                "nested PackStruct is unsupported",
            ));
        }
    }
    Ok(())
}

pub(super) fn resolve_base_ptr(
    src: &BasePtrSource,
    derive_sources: &BTreeMap<String, u64>,
) -> Result<u64, CudaError> {
    match src {
        BasePtrSource::Fixed(ptr) => Ok(*ptr),
        BasePtrSource::DeriveSource(name) => derive_sources.get(name).copied().ok_or_else(|| {
            CudaError::caller_api(
                format!("buffers.{name}"),
                "active Source buffer during Derive",
                "unmounted",
                "load-time Source buffer is only live during Derive execution",
            )
        }),
    }
}
