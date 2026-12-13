//! Compiled flat launch tables, scalar expression evaluator, argument packing buffers,
//! CUDA module/graph RAII owners, and double-buffered host input staging ring.

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::Arc;

use makos_step::{BufferKind, DType, DimExpr, ProgramKind, ScalarConst, encode_scalar_le_bytes};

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

    pub(super) fn is_const(&self) -> bool {
        match self {
            Self::Const(_) => true,
            Self::Var(_) => false,
            Self::Add(a, b) | Self::Mul(a, b) => a.is_const() && b.is_const(),
            Self::CeilDiv(inner, _) | Self::Clamp { expr: inner, .. } => inner.is_const(),
        }
    }

    pub(super) fn eval_checked(&self, var_vals: &[u64]) -> Option<u64> {
        match self {
            Self::Const(v) => Some(*v),
            Self::Var(idx) => var_vals.get(*idx).copied(),
            Self::Add(a, b) => a
                .eval_checked(var_vals)?
                .checked_add(b.eval_checked(var_vals)?),
            Self::Mul(a, b) => a
                .eval_checked(var_vals)?
                .checked_mul(b.eval_checked(var_vals)?),
            Self::CeilDiv(inner, d) => {
                if *d == 0 {
                    return None;
                }
                Some(inner.eval_checked(var_vals)?.div_ceil(*d))
            }
            Self::Clamp { expr, start, len } => Some(
                expr.eval_checked(var_vals)?
                    .saturating_sub(*start)
                    .min(*len),
            ),
        }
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

#[derive(Clone, Debug)]
pub(super) enum BasePtrSource {
    /// Permanent fixed device address baked at compile time (Weight, State, Carry, Input, Output, Workspace, Scratch).
    Fixed(u64),
    /// Load-time temporary `Source` buffer resolved only during `ProgramKind::Derive`.
    DeriveSource(String),
}

/// Static backing memory geometry attached to a compiled pointer argument.
#[derive(Clone, Debug)]
pub(super) enum PointerBacking {
    /// Contiguous device allocation or workspace arena slice `[base, base + size_bytes)`.
    Contiguous {
        base: BasePtrSource,
        size_bytes: u64,
    },
    /// Strided plane inside a merged permanent `VmmStatePool` (`Paged` or `PerSeq`).
    ///
    /// Multiple planes share one fixed `VmmRegion` (`pool_base..pool_end`) at disjoint
    /// intra-frame byte ranges `[plane_offset, plane_offset + plane_logical_bytes)`.
    StridedPlane {
        pool_base: u64,
        pool_end: u64,
        plane_offset: u64,
        plane_logical_bytes: u64,
    },
}

impl PointerBacking {
    pub(super) const fn is_fixed(&self) -> bool {
        match self {
            Self::Contiguous {
                base: BasePtrSource::Fixed(_),
                ..
            }
            | Self::StridedPlane { .. } => true,
            Self::Contiguous {
                base: BasePtrSource::DeriveSource(_),
                ..
            } => false,
        }
    }
}

/// Concrete device memory geometry resolved at compile time or launch boundary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SpanGeom {
    /// Half-open contiguous device address range `[start, end)`.
    Contiguous { start: u64, end: u64 },
    /// Strided plane inside a merged VMM state pool `[pool_base, pool_end)` occupying
    /// intra-frame byte range `[plane_start, plane_end)` in every physical frame.
    StridedPlane {
        pool_base: u64,
        pool_end: u64,
        plane_start: u64,
        plane_end: u64,
    },
}

#[inline]
const fn ranges_overlap(s1: u64, e1: u64, s2: u64, e2: u64) -> bool {
    s1 < e1 && s2 < e2 && s1 < e2 && s2 < e1
}

impl SpanGeom {
    /// Returns `true` iff two address geometries intersect.
    #[must_use]
    pub(super) const fn overlaps(&self, other: &Self) -> bool {
        match (*self, *other) {
            (Self::Contiguous { start: s1, end: e1 }, Self::Contiguous { start: s2, end: e2 }) => {
                ranges_overlap(s1, e1, s2, e2)
            }
            (
                Self::StridedPlane {
                    pool_base: pb1,
                    pool_end: pe1,
                    plane_start: ps1,
                    plane_end: pne1,
                },
                Self::StridedPlane {
                    pool_base: pb2,
                    pool_end: pe2,
                    plane_start: ps2,
                    plane_end: pne2,
                },
            ) => {
                if pb1 == pb2 {
                    ranges_overlap(ps1, pne1, ps2, pne2)
                } else {
                    ranges_overlap(pb1, pe1, pb2, pe2)
                }
            }
            (
                Self::Contiguous { start, end },
                Self::StridedPlane {
                    pool_base,
                    pool_end,
                    ..
                },
            )
            | (
                Self::StridedPlane {
                    pool_base,
                    pool_end,
                    ..
                },
                Self::Contiguous { start, end },
            ) => ranges_overlap(start, end, pool_base, pool_end),
        }
    }
}

/// Concrete device memory span resolved at compile time (constant launches) or launch boundary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ResolvedSpan {
    /// Launch argument ordinal used strictly on cold error formatting paths.
    pub(super) arg_idx: u16,
    pub(super) is_write: bool,
    pub(super) geom: SpanGeom,
}

impl ResolvedSpan {
    /// Returns `true` iff at least one span is writable and their address footprints intersect.
    #[must_use]
    pub(super) const fn conflicts_with(&self, other: &Self) -> bool {
        (self.is_write || other.is_write) && self.geom.overlaps(&other.geom)
    }

    #[cold]
    fn describe(&self) -> String {
        let mode = if self.is_write { "write" } else { "read" };
        match self.geom {
            SpanGeom::Contiguous { start, end } => {
                format!("arg[{}] ({mode}, 0x{start:x}..0x{end:x})", self.arg_idx)
            }
            SpanGeom::StridedPlane {
                pool_base,
                pool_end,
                plane_start,
                plane_end,
            } => format!(
                "arg[{}] ({mode}, pool 0x{pool_base:x}..0x{pool_end:x}, plane {plane_start}..{plane_end})",
                self.arg_idx
            ),
        }
    }
}

const EMPTY_SPAN: ResolvedSpan = ResolvedSpan {
    arg_idx: 0,
    is_write: false,
    geom: SpanGeom::Contiguous { start: 0, end: 0 },
};

/// Inline stack capacity for launch-boundary span disjointness checks (zero heap allocation
/// for typical launches; transparently spills to `Vec` only when a launch exceeds 16 spans).
const INLINE_SPAN_CAP: usize = 16;

pub(super) struct SpanCollector {
    inline: [ResolvedSpan; INLINE_SPAN_CAP],
    inline_len: usize,
    overflow: Vec<ResolvedSpan>,
}

impl SpanCollector {
    pub(super) const fn new() -> Self {
        Self {
            inline: [EMPTY_SPAN; INLINE_SPAN_CAP],
            inline_len: 0,
            overflow: Vec::new(),
        }
    }

    pub(super) fn push_checked(
        &mut self,
        span: ResolvedSpan,
    ) -> Result<(), (ResolvedSpan, ResolvedSpan)> {
        for existing in &self.inline[..self.inline_len] {
            if existing.conflicts_with(&span) {
                return Err((*existing, span));
            }
        }
        for existing in &self.overflow {
            if existing.conflicts_with(&span) {
                return Err((*existing, span));
            }
        }
        if self.inline_len < INLINE_SPAN_CAP {
            self.inline[self.inline_len] = span;
            self.inline_len += 1;
        } else {
            self.overflow.push(span);
        }
        Ok(())
    }
}

/// Zero-allocation borrowed call metadata used strictly on cold error formatting paths.
#[derive(Clone, Copy)]
pub(super) struct LaunchErrCtx<'a> {
    pub(super) prog_name: &'a str,
    pub(super) call_idx: usize,
    pub(super) op_name: &'a str,
}

/// Borrowed launch evaluation inputs bundled to keep pointer/span resolution compact.
#[derive(Clone, Copy)]
pub(super) struct LaunchEvalCtx<'a> {
    pub(super) var_vals: &'a [u64],
    pub(super) derive_sources: &'a BTreeMap<String, u64>,
    pub(super) err_ctx: LaunchErrCtx<'a>,
}

#[cold]
fn span_conflict_error(
    err_ctx: LaunchErrCtx<'_>,
    existing: ResolvedSpan,
    incoming: ResolvedSpan,
) -> CudaError {
    CudaError::caller_api(
        format!(
            "programs.{}.calls[{}] ({})",
            err_ctx.prog_name, err_ctx.call_idx, err_ctx.op_name
        ),
        "disjoint device memory spans for distinct writable launch parameters",
        format!("{} overlaps {}", existing.describe(), incoming.describe()),
        "runtime launch parameter pointer spans alias writable device memory",
    )
}

#[inline]
fn push_span_or_err(
    spans: &mut SpanCollector,
    span: ResolvedSpan,
    err_ctx: LaunchErrCtx<'_>,
) -> Result<(), CudaError> {
    spans
        .push_checked(span)
        .map_err(|(existing, incoming)| span_conflict_error(err_ctx, existing, incoming))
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
        backing: PointerBacking,
        call_offset: CompiledScalarExpr,
        launch_offset: CompiledScalarExpr,
        arg_idx: u16,
        is_write: bool,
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
    TensorMap {
        map: Box<CUtensorMap>,
        span: ResolvedSpan,
    },
}

/// Returns `true` when every pointer/tensormap argument in `args` (including packed fields)
/// resolves to a fixed compile-time constant span validated during graph compilation.
pub(super) fn kernel_args_all_spans_const(args: &[CompiledArg]) -> bool {
    args.iter().all(|arg| match arg {
        CompiledArg::Pointer {
            backing,
            call_offset,
            launch_offset,
            ..
        } => backing.is_fixed() && call_offset.is_const() && launch_offset.is_const(),
        CompiledArg::Pack { fields, .. } => fields
            .iter()
            .all(|f| kernel_args_all_spans_const(std::slice::from_ref(f.value.as_ref()))),
        CompiledArg::TensorMap { .. } | CompiledArg::Scalar { .. } | CompiledArg::Const(_) => true,
    })
}

#[derive(Clone)]
pub(super) struct CompiledGemmArg {
    pub(super) backing: PointerBacking,
    pub(super) call_offset: CompiledScalarExpr,
    pub(super) launch_offset: CompiledScalarExpr,
    pub(super) dtype: DType,
}

impl CompiledGemmArg {
    pub(super) fn is_const_span(&self) -> bool {
        self.backing.is_fixed() && self.call_offset.is_const() && self.launch_offset.is_const()
    }
}

#[derive(Clone)]
pub(super) struct CompiledGemmLaunch {
    pub(super) trans_a: bool,
    pub(super) trans_b: bool,
    pub(super) accumulate: bool,
    pub(super) a: CompiledGemmArg,
    pub(super) b: CompiledGemmArg,
    pub(super) d: CompiledGemmArg,
    pub(super) m: CompiledScalarExpr,
    pub(super) n: CompiledScalarExpr,
    pub(super) k: CompiledScalarExpr,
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
        all_spans_const: bool,
        args: Vec<CompiledArg>,
    },
    CublasLtGemm(Box<CompiledGemmLaunch>),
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

fn narrow_scalar_le_bytes(
    val: u64,
    width_bytes: usize,
    subject: &'static str,
) -> Result<([u8; 8], usize), CudaError> {
    let mut raw = [0u8; 8];
    match width_bytes {
        1 => {
            let narrow = u8::try_from(val).map_err(|_| {
                CudaError::caller_api(
                    subject,
                    "value in 0..=u8::MAX",
                    val.to_string(),
                    "runtime 1-byte scalar argument overflows u8",
                )
            })?;
            raw[0] = narrow;
            Ok((raw, 1))
        }
        2 => {
            let narrow = u16::try_from(val).map_err(|_| {
                CudaError::caller_api(
                    subject,
                    "value in 0..=u16::MAX",
                    val.to_string(),
                    "runtime 2-byte scalar argument overflows u16",
                )
            })?;
            raw[..2].copy_from_slice(&narrow.to_le_bytes());
            Ok((raw, 2))
        }
        4 => {
            let narrow = u32::try_from(val).map_err(|_| {
                CudaError::caller_api(
                    subject,
                    "value in 0..=u32::MAX",
                    val.to_string(),
                    "runtime 4-byte scalar argument overflows u32",
                )
            })?;
            raw[..4].copy_from_slice(&narrow.to_le_bytes());
            Ok((raw, 4))
        }
        8 => {
            raw.copy_from_slice(&val.to_le_bytes());
            Ok((raw, 8))
        }
        other => Err(CudaError::verify(
            subject,
            "width in {1, 2, 4, 8}",
            other.to_string(),
            "unsupported scalar argument width",
        )),
    }
}

fn arg_value_from_le_bytes(
    raw: [u8; 8],
    width_bytes: usize,
    subject: &'static str,
) -> Result<ArgValue, CudaError> {
    match width_bytes {
        1 => Ok(ArgValue::U8(raw[0])),
        2 => Ok(ArgValue::U16(u16::from_le_bytes([raw[0], raw[1]]))),
        4 => Ok(ArgValue::U32(u32::from_le_bytes([
            raw[0], raw[1], raw[2], raw[3],
        ]))),
        8 => Ok(ArgValue::U64(u64::from_le_bytes(raw))),
        other => Err(CudaError::verify(
            subject,
            "width in {1, 2, 4, 8}",
            other.to_string(),
            "unsupported scalar argument width",
        )),
    }
}

impl ArgStorage {
    pub(super) fn build(
        args: &[CompiledArg],
        eval: LaunchEvalCtx<'_>,
        check_spans: bool,
    ) -> Result<Self, CudaError> {
        if check_spans {
            let mut spans = SpanCollector::new();
            Self::build_inner(args, eval, Some(&mut spans))
        } else {
            Self::build_inner(args, eval, None)
        }
    }

    fn build_inner(
        args: &[CompiledArg],
        eval: LaunchEvalCtx<'_>,
        mut spans: Option<&mut SpanCollector>,
    ) -> Result<Self, CudaError> {
        let mut values = Vec::with_capacity(args.len());
        for arg in args {
            match arg {
                CompiledArg::Pointer {
                    backing,
                    call_offset,
                    launch_offset,
                    arg_idx,
                    is_write,
                } => {
                    let (ptr, span) = resolve_pointer_and_span(
                        backing,
                        call_offset,
                        launch_offset,
                        None,
                        *arg_idx,
                        *is_write,
                        eval,
                    )?;
                    if let Some(ref mut collector) = spans {
                        push_span_or_err(collector, span, eval.err_ctx)?;
                    }
                    values.push(ArgValue::U64(ptr));
                }
                CompiledArg::Scalar { expr, width_bytes } => {
                    let (raw, w) = narrow_scalar_le_bytes(
                        expr.eval(eval.var_vals),
                        *width_bytes,
                        "kernel_arg.scalar",
                    )?;
                    values.push(arg_value_from_le_bytes(raw, w, "kernel_arg.scalar")?);
                }
                CompiledArg::Const(val) => {
                    let mut raw = [0u8; 8];
                    let w = encode_scalar_le_bytes(*val, &mut raw);
                    values.push(arg_value_from_le_bytes(raw, w, "kernel_arg.const")?);
                }
                CompiledArg::Pack {
                    total_bytes,
                    fields,
                } => {
                    let mut buf = AlignedPackBuf::new(*total_bytes);
                    for field in fields {
                        write_packed_field(&mut buf, field, eval, spans.as_deref_mut())?;
                    }
                    values.push(ArgValue::Packed(buf));
                }
                CompiledArg::TensorMap { map, span } => {
                    if let Some(ref mut collector) = spans {
                        push_span_or_err(collector, *span, eval.err_ctx)?;
                    }
                    values.push(ArgValue::TensorMap(std::ptr::from_ref(map.as_ref())));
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
    field: &CompiledPackField,
    eval: LaunchEvalCtx<'_>,
    spans: Option<&mut SpanCollector>,
) -> Result<(), CudaError> {
    let byte_offset = field.byte_offset;
    let width_bytes = field.width_bytes;
    match field.value.as_ref() {
        CompiledArg::Pointer {
            backing,
            call_offset,
            launch_offset,
            arg_idx,
            is_write,
        } => {
            if width_bytes != 8 {
                return Err(CudaError::verify(
                    "pack.pointer",
                    "8 bytes",
                    width_bytes.to_string(),
                    "packed pointer field width mismatch",
                ));
            }
            let (ptr, span) = resolve_pointer_and_span(
                backing,
                call_offset,
                launch_offset,
                None,
                *arg_idx,
                *is_write,
                eval,
            )?;
            if let Some(collector) = spans {
                push_span_or_err(collector, span, eval.err_ctx)?;
            }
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
            let (raw, w) =
                narrow_scalar_le_bytes(expr.eval(eval.var_vals), *scalar_width, "pack.scalar")?;
            dst.write_at(byte_offset, &raw[..w])?;
        }
        CompiledArg::Const(val) => {
            let mut raw = [0u8; 8];
            let w = encode_scalar_le_bytes(*val, &mut raw);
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
        CompiledArg::TensorMap { map, span } => {
            if width_bytes != 128 {
                return Err(CudaError::verify(
                    "pack.tensormap",
                    "128 bytes",
                    width_bytes.to_string(),
                    "packed TensorMap field width mismatch",
                ));
            }
            if let Some(collector) = spans {
                push_span_or_err(collector, *span, eval.err_ctx)?;
            }
            let mut raw = [0u8; 128];
            for (i, &word) in map.opaque.iter().enumerate() {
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

pub(super) fn resolve_pointer_and_span(
    backing: &PointerBacking,
    call_offset: &CompiledScalarExpr,
    launch_offset: &CompiledScalarExpr,
    exact_len: Option<u64>,
    arg_idx: u16,
    is_write: bool,
    eval: LaunchEvalCtx<'_>,
) -> Result<(u64, ResolvedSpan), CudaError> {
    let err_ctx = eval.err_ctx;
    let c_off = call_offset.eval_checked(eval.var_vals).ok_or_else(|| {
        pointer_bounds_error(
            err_ctx,
            arg_idx,
            "non-overflowing call byte_offset",
            "overflow".to_owned(),
            "runtime call byte_offset overflowed u64",
        )
    })?;
    let l_off = launch_offset.eval_checked(eval.var_vals).ok_or_else(|| {
        pointer_bounds_error(
            err_ctx,
            arg_idx,
            "non-overflowing launch byte_offset",
            "overflow".to_owned(),
            "runtime launch byte_offset overflowed u64",
        )
    })?;
    let total_off = c_off.checked_add(l_off).ok_or_else(|| {
        pointer_bounds_error(
            err_ctx,
            arg_idx,
            "call_offset + launch_offset fitting in u64",
            format!("{c_off} + {l_off}"),
            "runtime pointer byte offset overflowed u64",
        )
    })?;

    match backing {
        PointerBacking::Contiguous { base, size_bytes } => {
            let backing_start = resolve_base_ptr(base, eval.derive_sources)?;
            let backing_end = backing_start.checked_add(*size_bytes).ok_or_else(|| {
                pointer_bounds_error(
                    err_ctx,
                    arg_idx,
                    "valid backing device range",
                    format!("0x{backing_start:x} + {size_bytes}"),
                    "backing device range end overflowed u64",
                )
            })?;
            let start = backing_start.checked_add(total_off).ok_or_else(|| {
                pointer_bounds_error(
                    err_ctx,
                    arg_idx,
                    format!("0x{backing_start:x}..0x{backing_end:x}"),
                    format!("0x{backing_start:x} + {total_off}"),
                    "runtime pointer addition overflowed u64",
                )
            })?;
            let end = match exact_len {
                Some(0) => {
                    return Err(pointer_bounds_error(
                        err_ctx,
                        arg_idx,
                        "positive access byte length",
                        "0 bytes".to_owned(),
                        "runtime pointer access length evaluated to 0",
                    ));
                }
                Some(len) => start.checked_add(len).ok_or_else(|| {
                    pointer_bounds_error(
                        err_ctx,
                        arg_idx,
                        format!("0x{backing_start:x}..0x{backing_end:x}"),
                        format!("0x{start:x} + {len}"),
                        "runtime pointer span end overflowed u64",
                    )
                })?,
                None => backing_end,
            };
            if start < backing_start || start >= backing_end || end > backing_end || start >= end {
                return Err(pointer_bounds_error(
                    err_ctx,
                    arg_idx,
                    format!("span contained in 0x{backing_start:x}..0x{backing_end:x}"),
                    format!("0x{start:x}..0x{end:x} (offset {total_off})"),
                    "runtime pointer span escapes backing device buffer bounds",
                ));
            }
            Ok((
                start,
                ResolvedSpan {
                    arg_idx,
                    is_write,
                    geom: SpanGeom::Contiguous { start, end },
                },
            ))
        }
        PointerBacking::StridedPlane {
            pool_base,
            pool_end,
            plane_offset,
            plane_logical_bytes,
        } => {
            let plane_backing_end =
                plane_offset
                    .checked_add(*plane_logical_bytes)
                    .ok_or_else(|| {
                        pointer_bounds_error(
                            err_ctx,
                            arg_idx,
                            "valid state plane intra-frame range",
                            format!("{plane_offset} + {plane_logical_bytes}"),
                            "state plane backing range overflowed u64",
                        )
                    })?;
            let plane_start = plane_offset.checked_add(total_off).ok_or_else(|| {
                pointer_bounds_error(
                    err_ctx,
                    arg_idx,
                    format!("{plane_offset}..{plane_backing_end}"),
                    format!("{plane_offset} + {total_off}"),
                    "runtime state plane offset overflowed u64",
                )
            })?;
            if plane_start < *plane_offset || plane_start >= plane_backing_end {
                return Err(pointer_bounds_error(
                    err_ctx,
                    arg_idx,
                    format!("intra-frame offset within {plane_offset}..{plane_backing_end}"),
                    format!("{plane_start} (offset {total_off})"),
                    "runtime state plane offset escapes plane bounds inside merged VMM frame",
                ));
            }
            let ptr = pool_base.checked_add(plane_start).ok_or_else(|| {
                pointer_bounds_error(
                    err_ctx,
                    arg_idx,
                    format!("0x{pool_base:x}..0x{pool_end:x}"),
                    format!("0x{pool_base:x} + {plane_start}"),
                    "runtime state plane device pointer overflowed u64",
                )
            })?;
            let plane_end = match exact_len {
                Some(0) => {
                    return Err(pointer_bounds_error(
                        err_ctx,
                        arg_idx,
                        "positive state plane byte length",
                        "0 bytes".to_owned(),
                        "runtime state plane access length evaluated to 0",
                    ));
                }
                Some(len) => {
                    let access_end = ptr.checked_add(len).ok_or_else(|| {
                        pointer_bounds_error(
                            err_ctx,
                            arg_idx,
                            format!("within VMM pool 0x{pool_base:x}..0x{pool_end:x}"),
                            format!("0x{ptr:x} + {len}"),
                            "runtime state plane footprint end overflowed u64",
                        )
                    })?;
                    if ptr < *pool_base || access_end > *pool_end {
                        return Err(pointer_bounds_error(
                            err_ctx,
                            arg_idx,
                            format!("span within VMM pool 0x{pool_base:x}..0x{pool_end:x}"),
                            format!("0x{ptr:x}..0x{access_end:x}"),
                            "runtime state plane footprint escapes VMM pool bounds",
                        ));
                    }
                    plane_start
                        .checked_add(len)
                        .map_or(plane_backing_end, |end| end.min(plane_backing_end))
                }
                None => {
                    if ptr < *pool_base || ptr >= *pool_end {
                        return Err(pointer_bounds_error(
                            err_ctx,
                            arg_idx,
                            format!("pointer within VMM pool 0x{pool_base:x}..0x{pool_end:x}"),
                            format!("0x{ptr:x}"),
                            "runtime state plane device pointer escapes VMM pool bounds",
                        ));
                    }
                    plane_backing_end
                }
            };
            Ok((
                ptr,
                ResolvedSpan {
                    arg_idx,
                    is_write,
                    geom: SpanGeom::StridedPlane {
                        pool_base: *pool_base,
                        pool_end: *pool_end,
                        plane_start,
                        plane_end,
                    },
                },
            ))
        }
    }
}

#[cold]
fn pointer_bounds_error(
    err_ctx: LaunchErrCtx<'_>,
    arg_idx: u16,
    expected: impl Into<String>,
    actual: String,
    message: &'static str,
) -> CudaError {
    CudaError::caller_api(
        format!(
            "programs.{}.calls[{}] ({}).arg[{arg_idx}]",
            err_ctx.prog_name, err_ctx.call_idx, err_ctx.op_name
        ),
        expected,
        actual,
        message,
    )
}

pub(super) struct ResolvedGemmLaunch {
    pub(super) a_ptr: u64,
    pub(super) b_ptr: u64,
    pub(super) d_ptr: u64,
    pub(super) m: u64,
    pub(super) n: u64,
    pub(super) k: u64,
}

pub(super) fn resolve_gemm_launch(
    gemm: &CompiledGemmLaunch,
    eval: LaunchEvalCtx<'_>,
) -> Result<ResolvedGemmLaunch, CudaError> {
    let err_ctx = eval.err_ctx;
    let mv = gemm.m.eval_checked(eval.var_vals).ok_or_else(|| {
        pointer_bounds_error(
            err_ctx,
            0,
            "non-overflowing GEMM m",
            "overflow".to_owned(),
            "runtime GEMM m expression overflowed u64",
        )
    })?;
    let nv = gemm.n.eval_checked(eval.var_vals).ok_or_else(|| {
        pointer_bounds_error(
            err_ctx,
            1,
            "non-overflowing GEMM n",
            "overflow".to_owned(),
            "runtime GEMM n expression overflowed u64",
        )
    })?;
    let kv = gemm.k.eval_checked(eval.var_vals).ok_or_else(|| {
        pointer_bounds_error(
            err_ctx,
            2,
            "non-overflowing GEMM k",
            "overflow".to_owned(),
            "runtime GEMM k expression overflowed u64",
        )
    })?;
    if mv == 0 || nv == 0 || kv == 0 {
        return Err(CudaError::caller_api(
            format!(
                "programs.{}.calls[{}] ({})",
                err_ctx.prog_name, err_ctx.call_idx, err_ctx.op_name
            ),
            "positive GEMM dimensions m, n, k",
            format!("m={mv}, n={nv}, k={kv}"),
            "runtime GEMM dimensions evaluated to 0",
        ));
    }
    let a_bytes = mv
        .checked_mul(kv)
        .and_then(|c| gemm.a.dtype.bytes_for_elements(c))
        .ok_or_else(|| {
            pointer_bounds_error(
                err_ctx,
                0,
                "GEMM matrix A byte size fitting in u64",
                format!("m={mv}, k={kv}, dtype={:?}", gemm.a.dtype),
                "runtime GEMM matrix A byte size overflowed u64",
            )
        })?;
    let b_bytes = kv
        .checked_mul(nv)
        .and_then(|c| gemm.b.dtype.bytes_for_elements(c))
        .ok_or_else(|| {
            pointer_bounds_error(
                err_ctx,
                1,
                "GEMM matrix B byte size fitting in u64",
                format!("k={kv}, n={nv}, dtype={:?}", gemm.b.dtype),
                "runtime GEMM matrix B byte size overflowed u64",
            )
        })?;
    let d_bytes = mv
        .checked_mul(nv)
        .and_then(|c| gemm.d.dtype.bytes_for_elements(c))
        .ok_or_else(|| {
            pointer_bounds_error(
                err_ctx,
                2,
                "GEMM matrix D byte size fitting in u64",
                format!("m={mv}, n={nv}, dtype={:?}", gemm.d.dtype),
                "runtime GEMM matrix D byte size overflowed u64",
            )
        })?;

    let (a_ptr, a_span) = resolve_pointer_and_span(
        &gemm.a.backing,
        &gemm.a.call_offset,
        &gemm.a.launch_offset,
        Some(a_bytes),
        0,
        false,
        eval,
    )?;
    let (b_ptr, b_span) = resolve_pointer_and_span(
        &gemm.b.backing,
        &gemm.b.call_offset,
        &gemm.b.launch_offset,
        Some(b_bytes),
        1,
        false,
        eval,
    )?;
    let (d_ptr, d_span) = resolve_pointer_and_span(
        &gemm.d.backing,
        &gemm.d.call_offset,
        &gemm.d.launch_offset,
        Some(d_bytes),
        2,
        true,
        eval,
    )?;
    if a_span.conflicts_with(&d_span) {
        return Err(span_conflict_error(err_ctx, a_span, d_span));
    }
    if b_span.conflicts_with(&d_span) {
        return Err(span_conflict_error(err_ctx, b_span, d_span));
    }

    Ok(ResolvedGemmLaunch {
        a_ptr,
        b_ptr,
        d_ptr,
        m: mv,
        n: nv,
        k: kv,
    })
}

/// Compile-time eager pointer bounds & writable-aliasing check for constant launches
/// (and any constant pointer subset within mixed launches).
pub(super) fn validate_compiled_launch_const_spans(
    launch: &CompiledLaunch,
    err_ctx: LaunchErrCtx<'_>,
) -> Result<(), CudaError> {
    if let Some(ref w) = launch.when
        && w.expr.is_const()
        && w.expr
            .eval_checked(&[])
            .is_some_and(|v| v < w.min || v > w.max)
    {
        return Ok(());
    }
    let empty_sources = BTreeMap::new();
    let eval = LaunchEvalCtx {
        var_vals: &[],
        derive_sources: &empty_sources,
        err_ctx,
    };
    match &launch.kind {
        CompiledLaunchKind::Kernel { args, .. } => {
            let mut spans = SpanCollector::new();
            collect_const_kernel_arg_spans(args, eval, &mut spans)
        }
        CompiledLaunchKind::CublasLtGemm(gemm) => {
            if gemm.a.is_const_span()
                && gemm.b.is_const_span()
                && gemm.d.is_const_span()
                && gemm.m.is_const()
                && gemm.n.is_const()
                && gemm.k.is_const()
            {
                let _ = resolve_gemm_launch(gemm, eval)?;
            }
            Ok(())
        }
    }
}

fn collect_const_kernel_arg_spans(
    args: &[CompiledArg],
    eval: LaunchEvalCtx<'_>,
    spans: &mut SpanCollector,
) -> Result<(), CudaError> {
    for arg in args {
        match arg {
            CompiledArg::Pointer {
                backing,
                call_offset,
                launch_offset,
                arg_idx,
                is_write,
            } => {
                if backing.is_fixed() && call_offset.is_const() && launch_offset.is_const() {
                    let (_, span) = resolve_pointer_and_span(
                        backing,
                        call_offset,
                        launch_offset,
                        None,
                        *arg_idx,
                        *is_write,
                        eval,
                    )?;
                    push_span_or_err(spans, span, eval.err_ctx)?;
                }
            }
            CompiledArg::TensorMap { span, .. } => {
                push_span_or_err(spans, *span, eval.err_ctx)?;
            }
            CompiledArg::Pack { fields, .. } => {
                for field in fields {
                    collect_const_kernel_arg_spans(
                        std::slice::from_ref(field.value.as_ref()),
                        eval,
                        spans,
                    )?;
                }
            }
            CompiledArg::Scalar { .. } | CompiledArg::Const(_) => {}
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
