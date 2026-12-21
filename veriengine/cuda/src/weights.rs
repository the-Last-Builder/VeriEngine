//! GPU weight loading (`Tensors`, `EmptyTensors`, `DeviceTensors`), NUMA-pinned double-buffered
//! H2D streaming, and internal [`WeightStore`] owned privately by [`crate::Engine`].

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use veriengine_step::{
    BufferKind, CallArg, DType, Diagnostic, ProgramKind, StepGraphIr, VerifiedStepGraph,
    WeightOrigin, graph_ir,
};
use veriengine_weights::{
    HostTensors, RankAssignment, SafetensorsDir, TensorMeta, WeightBind, WeightBindings,
    checked_shape_product, read_disjoint_ops_to_host, resolve_weight_bind,
};

use crate::error::CudaError;
use crate::state_pool::StatePools;
use crate::sys::{CudaContext, CudaEvent, CudaStream, DeviceBuffer, PinnedHostBuffer};

/// Default pinned double-buffer chunk size (4 MiB per staging slot).
const DEFAULT_STAGING_CHUNK_BYTES: usize = 4 * 1024 * 1024;

/// Model-agnostic GPU weight source accepted by `Engine` load and weight refresh APIs.
///
/// Implemented for [`SafetensorsDir`] (zero-`mmap` multi-threaded `pread` + pinned double-buffered
/// H2D) and [`DeviceTensors`] (zero-disk direct device-to-device fast path).
pub trait Tensors: HostTensors {
    /// Returns `Some(self)` when this tensor source is GPU-resident ([`DeviceTensors`]), enabling
    /// direct device-to-device weight copies without host staging.
    fn as_device_tensors(&self) -> Option<&DeviceTensors> {
        None
    }
}

impl Tensors for SafetensorsDir {}

/// Zero-weight [`Tensors`] source for isolated single-op sandbox graphs that declare no bound
/// `Weight` or `Source` buffers (zero disk I/O).
#[derive(Clone, Copy, Debug, Default)]
pub struct EmptyTensors;

impl HostTensors for EmptyTensors {
    fn meta(&self, name: &str) -> Result<TensorMeta, Diagnostic> {
        Err(Diagnostic::weight_artifact(
            name,
            "graph without bound checkpoint tensors",
            name,
            "EmptyTensors contains no checkpoint tensors",
        ))
    }

    fn read_into_host(
        &self,
        name: &str,
        _byte_offset: u64,
        _dst: &mut [u8],
    ) -> Result<(), Diagnostic> {
        Err(Diagnostic::weight_artifact(
            name,
            "graph without bound checkpoint tensors",
            name,
            "EmptyTensors contains no checkpoint tensors",
        ))
    }

    fn bytes_read_from_disk(&self) -> u64 {
        0
    }
}

impl Tensors for EmptyTensors {}

// ============================================================================
// Device-Resident Tensor Source (Direct D2D for RL Weight Refresh & Tests)
// ============================================================================

/// Device-memory [`Tensors`] source supporting zero-disk direct D2D copies into resident weights.
pub struct DeviceTensors {
    ctx: Arc<CudaContext>,
    entries: BTreeMap<String, (TensorMeta, DeviceBuffer)>,
}

impl DeviceTensors {
    /// Creates an empty device tensor store on `ctx`.
    pub fn new(ctx: Arc<CudaContext>) -> Self {
        Self {
            ctx,
            entries: BTreeMap::new(),
        }
    }

    /// Uploads a host tensor payload into this device tensor store.
    pub fn insert_from_host(
        &mut self,
        name: impl Into<String>,
        dtype: DType,
        shape: Vec<u64>,
        bytes: &[u8],
    ) -> Result<(), CudaError> {
        let name = name.into();
        let elems = checked_shape_product(&shape).ok_or_else(|| {
            CudaError::weight_artifact(
                &name,
                "shape product in u64",
                format!("{shape:?}"),
                "overflow",
            )
        })?;
        let expected = dtype.bytes_for_elements(elems).ok_or_else(|| {
            CudaError::weight_artifact(
                &name,
                "byte length in u64",
                format!("{shape:?}"),
                "overflow",
            )
        })?;
        if bytes.len() as u64 != expected {
            return Err(CudaError::weight_artifact(
                &name,
                format!("{expected} bytes"),
                format!("{} bytes", bytes.len()),
                "DeviceTensors payload size mismatch",
            ));
        }
        let dev_buf = DeviceBuffer::alloc_zeroed(Arc::clone(&self.ctx), bytes.len())?;
        dev_buf.copy_from_host(0, bytes)?;
        self.entries.insert(
            name,
            (
                TensorMeta {
                    dtype,
                    shape,
                    byte_len: expected,
                },
                dev_buf,
            ),
        );
        Ok(())
    }

    /// Cumulative bytes read from disk (`0` for device-resident tensor stores).
    pub fn bytes_read_from_disk(&self) -> u64 {
        0
    }

    pub(crate) fn copy_to_device_on_stream(
        &self,
        name: &str,
        byte_offset: u64,
        dst: &DeviceBuffer,
        dst_offset: usize,
        len: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let (meta, buf) = self.entries.get(name).ok_or_else(|| {
            CudaError::weight_artifact(
                name,
                "present tensor in DeviceTensors",
                "missing",
                "tensor not found",
            )
        })?;
        let end = byte_offset.checked_add(len as u64).ok_or_else(|| {
            CudaError::weight_artifact(name, "in-bounds copy", "overflow", "copy offset overflow")
        })?;
        if end > meta.byte_len {
            return Err(CudaError::weight_artifact(
                name,
                format!("<= {} bytes", meta.byte_len),
                format!("{byte_offset} + {len}"),
                "device tensor copy out of bounds",
            ));
        }
        let src_offset = usize::try_from(byte_offset).map_err(|_| {
            CudaError::weight_artifact(
                name,
                "offset in usize",
                byte_offset.to_string(),
                "copy offset overflow",
            )
        })?;
        dst.copy_from_device_async(
            dst_offset,
            buf,
            src_offset,
            len,
            stream,
            "cuMemcpyDtoDAsync(DeviceTensors)",
        )
    }
}

impl HostTensors for DeviceTensors {
    fn meta(&self, name: &str) -> Result<TensorMeta, Diagnostic> {
        self.entries
            .get(name)
            .map(|(m, _)| m.clone())
            .ok_or_else(|| {
                Diagnostic::weight_artifact(
                    name,
                    "present tensor in DeviceTensors",
                    "missing",
                    "tensor not found",
                )
            })
    }

    fn read_into_host(
        &self,
        name: &str,
        byte_offset: u64,
        dst: &mut [u8],
    ) -> Result<(), Diagnostic> {
        let (_, buf) = self.entries.get(name).ok_or_else(|| {
            Diagnostic::weight_artifact(
                name,
                "present tensor in DeviceTensors",
                "missing",
                "tensor not found",
            )
        })?;
        let off = usize::try_from(byte_offset).map_err(|_| {
            Diagnostic::weight_artifact(
                name,
                "offset in usize",
                byte_offset.to_string(),
                "offset overflow",
            )
        })?;
        buf.copy_to_host(off, dst)
    }

    fn bytes_read_from_disk(&self) -> u64 {
        0
    }
}

impl Tensors for DeviceTensors {
    fn as_device_tensors(&self) -> Option<&DeviceTensors> {
        Some(self)
    }
}

// ============================================================================
// Internal Resident Weight & Carry Store (Owned Privately by Engine)
// ============================================================================

pub(crate) enum WeightBacking {
    Device(DeviceBuffer),
    HostMapped {
        buffer: PinnedHostBuffer,
        device_ptr: u64,
    },
}

impl WeightBacking {
    pub(crate) fn device_ptr(&self) -> u64 {
        match self {
            WeightBacking::Device(buf) => buf.device_ptr(),
            WeightBacking::HostMapped { device_ptr, .. } => *device_ptr,
        }
    }

    pub(crate) fn size_bytes(&self) -> usize {
        match self {
            WeightBacking::Device(buf) => buf.size_bytes(),
            WeightBacking::HostMapped { buffer, .. } => buffer.size_bytes(),
        }
    }

    pub(crate) fn copy_to_host_on_stream(
        &self,
        byte_offset: usize,
        dst: &mut [u8],
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        match self {
            WeightBacking::Device(buf) => buf.copy_to_host_on_stream(byte_offset, dst, stream),
            WeightBacking::HostMapped { buffer, .. } => {
                let end = byte_offset.checked_add(dst.len()).ok_or_else(|| {
                    CudaError::caller_api(
                        "WeightBacking::copy_to_host_on_stream",
                        "in-bounds offset",
                        "overflow",
                        "offset overflow",
                    )
                })?;
                if end > buffer.size_bytes() {
                    return Err(CudaError::caller_api(
                        "WeightBacking::copy_to_host_on_stream",
                        format!("<= {} bytes", buffer.size_bytes()),
                        format!("{byte_offset} + {} bytes", dst.len()),
                        "read exceeds host-mapped weight buffer capacity",
                    ));
                }
                stream.synchronize()?;
                dst.copy_from_slice(&buffer.as_slice()[byte_offset..end]);
                Ok(())
            }
        }
    }
}

pub(crate) struct WeightEntry {
    pub(crate) buffer: WeightBacking,
    pub(crate) dtype: DType,
    pub(crate) bind: Option<WeightBind>,
}

/// Private owner of resident `BufferKind::Weight` and `BufferKind::Carry` GPU allocations
/// preserved at identical permanent device addresses across `Engine::swap_graph`.
pub(crate) struct WeightStore {
    ctx: Arc<CudaContext>,
    weights: BTreeMap<String, WeightEntry>,
    carry: BTreeMap<String, DeviceBuffer>,
    has_staging_init: bool,
    has_weight_dependent_init: bool,
}

impl WeightStore {
    pub(crate) fn allocate_and_load_bound(
        ctx: Arc<CudaContext>,
        state_pools: &StatePools,
        verified: &VerifiedStepGraph,
        weight_bindings: &WeightBindings,
        tensors: &dyn Tensors,
        ranks: &RankAssignment,
    ) -> Result<Self, CudaError> {
        if let Err(mut errs) = weight_bindings.validate_against_graph(verified) {
            return Err(errs.diagnostics.remove(0));
        }
        let effective_ranks = ranks.validate_for_graph(verified.graph())?;
        let graph = graph_ir(verified.graph());
        let mut staging_pool = WeightStagingPool::new(Arc::clone(&ctx))?;
        let mut weights = BTreeMap::new();
        let mut carry = BTreeMap::new();

        state_pools.with_transfer_stream(|transfer_stream| {
            for decl in &graph.buffers {
                let name = &decl.name;
                let max_bytes = decl.max_bytes(&graph.vars).map_err(|err| {
                    CudaError::verify(
                        format!("buffers.{name}.shape"),
                        "evaluatable upper bound",
                        err.to_string(),
                        err.to_string(),
                    )
                })?;
                let size_usize = usize::try_from(max_bytes).map_err(|_| {
                    CudaError::verify(
                        format!("buffers.{name}.shape"),
                        "size fitting in usize",
                        max_bytes.to_string(),
                        "buffer byte size exceeds usize",
                    )
                })?;

                match decl.kind {
                    BufferKind::Weight { origin } => {
                        let (buffer, bind) = match origin {
                            WeightOrigin::External => {
                                let dev = DeviceBuffer::alloc_zeroed(Arc::clone(&ctx), size_usize)?;
                                let wb = weight_bindings.get(name).ok_or_else(|| {
                                    CudaError::weight_artifact(
                                        format!("weights.{name}"),
                                        "declared WeightBind entry",
                                        "missing",
                                        "external Weight buffer missing from WeightBindings",
                                    )
                                })?;
                                staging_pool.load_weight_bind(
                                    transfer_stream,
                                    WeightBindTarget {
                                        buffer_name: name,
                                        bind: wb,
                                        expected_dtype: decl.dtype,
                                        dst: &dev,
                                    },
                                    tensors,
                                    &effective_ranks,
                                )?;
                                (WeightBacking::Device(dev), Some(wb.clone()))
                            }
                            WeightOrigin::HostMapped => {
                                let wb = weight_bindings.get(name).ok_or_else(|| {
                                    CudaError::weight_artifact(
                                        format!("weights.{name}"),
                                        "declared WeightBind entry",
                                        "missing",
                                        "host-mapped Weight buffer missing from WeightBindings",
                                    )
                                })?;
                                let pinned = PinnedHostBuffer::alloc_device_mapped_with(
                                    Arc::clone(&ctx),
                                    size_usize,
                                    |dst_slice| {
                                        populate_host_mapped_weight(
                                            name,
                                            wb,
                                            decl.dtype,
                                            dst_slice,
                                            tensors,
                                            &effective_ranks,
                                        )
                                    },
                                )?;
                                let device_ptr = pinned.device_ptr().ok_or_else(|| {
                                    CudaError::cuda_driver(
                                        format!("weights.{name}"),
                                        "device-mapped UVA pointer",
                                        "None",
                                        "host-mapped weight buffer missing GPU device pointer",
                                    )
                                })?;
                                (
                                    WeightBacking::HostMapped {
                                        buffer: pinned,
                                        device_ptr,
                                    },
                                    Some(wb.clone()),
                                )
                            }
                            WeightOrigin::Derived => {
                                let dev = DeviceBuffer::alloc_zeroed(Arc::clone(&ctx), size_usize)?;
                                (WeightBacking::Device(dev), None)
                            }
                        };
                        weights.insert(
                            name.clone(),
                            WeightEntry {
                                buffer,
                                dtype: decl.dtype,
                                bind,
                            },
                        );
                    }
                    BufferKind::Carry if !decl.export => {
                        let buffer = DeviceBuffer::alloc_zeroed(Arc::clone(&ctx), size_usize)?;
                        carry.insert(name.clone(), buffer);
                    }
                    _ => {}
                }
            }
            Ok(())
        })?;

        let has_staging_init = graph
            .programs
            .iter()
            .any(|p| matches!(p.kind, ProgramKind::Init) && program_reads_staging(graph, p));
        let has_weight_dependent_init = graph
            .programs
            .iter()
            .any(|p| matches!(p.kind, ProgramKind::Init) && program_reads_weight(graph, p));

        Ok(Self {
            ctx,
            weights,
            carry,
            has_staging_init,
            has_weight_dependent_init,
        })
    }

    pub(crate) fn validate_bound_tensors(
        &self,
        tensors: &dyn HostTensors,
        effective_ranks: &RankAssignment,
    ) -> Result<(), CudaError> {
        for (name, entry) in &self.weights {
            if let Some(ref wb) = entry.bind {
                let _ = resolve_weight_bind(
                    name,
                    wb,
                    entry.dtype,
                    entry.buffer.size_bytes() as u64,
                    tensors,
                    effective_ranks,
                )?;
            }
        }
        Ok(())
    }

    pub(crate) fn external_bind_specs(&self) -> Vec<(String, WeightBind, DType, u64)> {
        let mut specs = Vec::new();
        for (name, entry) in &self.weights {
            if let Some(ref wb) = entry.bind {
                specs.push((
                    name.clone(),
                    wb.clone(),
                    entry.dtype,
                    entry.buffer.size_bytes() as u64,
                ));
            }
        }
        specs
    }

    pub(crate) fn refresh_bound_in_place(
        &mut self,
        state_pools: &StatePools,
        tensors: &dyn Tensors,
        effective_ranks: &RankAssignment,
    ) -> Result<(), CudaError> {
        let mut staging_pool = WeightStagingPool::new(Arc::clone(&self.ctx))?;
        state_pools.with_transfer_stream(|stream| {
            for (name, entry) in &mut self.weights {
                if let Some(ref wb) = entry.bind {
                    match &mut entry.buffer {
                        WeightBacking::Device(dev) => {
                            staging_pool.load_weight_bind(
                                stream,
                                WeightBindTarget {
                                    buffer_name: name,
                                    bind: wb,
                                    expected_dtype: entry.dtype,
                                    dst: dev,
                                },
                                tensors,
                                effective_ranks,
                            )?;
                        }
                        WeightBacking::HostMapped { buffer, .. } => {
                            populate_host_mapped_weight(
                                name,
                                wb,
                                entry.dtype,
                                buffer.as_mut_slice(),
                                tensors,
                                effective_ranks,
                            )?;
                        }
                    }
                }
            }
            Ok(())
        })
    }

    pub(crate) fn weight(&self, name: &str) -> Option<&WeightBacking> {
        self.weights.get(name).map(|w| &w.buffer)
    }

    pub(crate) fn carry(&self, name: &str) -> Option<&DeviceBuffer> {
        self.carry.get(name)
    }

    pub(crate) fn weight_device_ptrs(&self) -> BTreeMap<String, u64> {
        self.weights
            .iter()
            .map(|(k, v)| (k.clone(), v.buffer.device_ptr()))
            .collect()
    }

    pub(crate) fn has_refreshable_init(&self) -> bool {
        self.has_staging_init || self.has_weight_dependent_init
    }
}

/// Populates a host-mapped (`UVA`) weight slice directly in place using multi-threaded `pread`
/// (or host readback for `DeviceTensors`), achieving `1x` peak host RAM.
fn populate_host_mapped_weight(
    buffer_name: &str,
    bind: &WeightBind,
    expected_dtype: DType,
    dst: &mut [u8],
    tensors: &dyn Tensors,
    ranks: &RankAssignment,
) -> Result<(), CudaError> {
    let host_tensors: &dyn HostTensors = tensors;
    let plan = resolve_weight_bind(
        buffer_name,
        bind,
        expected_dtype,
        dst.len() as u64,
        host_tensors,
        ranks,
    )?;
    let ops: Vec<(&str, u64, usize, usize)> = plan
        .segments
        .iter()
        .map(|seg| {
            (
                seg.source_name.as_str(),
                seg.src_offset,
                seg.dst_offset,
                seg.len,
            )
        })
        .collect();
    read_disjoint_ops_to_host(host_tensors, &ops, dst)
}

/// Pure-CPU snapshot of every `Weight(External | HostMapped)` and refreshable `Staging` binding
/// needed to validate an incoming safetensors checkpoint directory off the CUDA thread (zero CUDA calls).
#[derive(Clone, Debug)]
pub struct WeightRefreshSpec {
    pub(crate) external_weights: Vec<(String, WeightBind, DType, u64)>,
    pub(crate) refreshable_stagings: Vec<(String, WeightBind, DType, u64)>,
    pub(crate) ranks: RankAssignment,
}

/// Pure-CPU validated checkpoint directory ready for atomic in-place commit into [`crate::Engine`].
pub struct PreparedWeightRefresh {
    pub(crate) tensors: SafetensorsDir,
}

/// Opens `dir` and validates 100% of external `Weight` and refreshable `Staging` bindings on the
/// calling CPU thread (zero CUDA Driver calls, zero host-RAM weight buffering).
pub fn prepare_weight_refresh_from_dir(
    dir: &Path,
    spec: &WeightRefreshSpec,
) -> Result<PreparedWeightRefresh, CudaError> {
    let tensors = SafetensorsDir::open(dir)?;
    for (name, bind, dtype, cap_bytes) in &spec.external_weights {
        let _ = resolve_weight_bind(name, bind, *dtype, *cap_bytes, &tensors, &spec.ranks)?;
    }
    for (name, bind, dtype, cap_bytes) in &spec.refreshable_stagings {
        let _ = resolve_weight_bind(name, bind, *dtype, *cap_bytes, &tensors, &spec.ranks)?;
    }
    Ok(PreparedWeightRefresh { tensors })
}

/// Returns `true` if `prog` reads any `BufferKind::Weight` buffer in `graph`.
pub(crate) fn program_reads_weight(
    graph: &StepGraphIr,
    prog: &veriengine_step::ProgramDecl,
) -> bool {
    for call in &prog.calls {
        for arg in &call.args {
            if let CallArg::Buffer { buf, .. } = arg
                && graph
                    .buf(*buf)
                    .is_some_and(|b| matches!(b.kind, BufferKind::Weight { .. }))
            {
                return true;
            }
        }
    }
    false
}

/// Returns `true` if `prog` reads any `BufferKind::Staging` buffer in `graph`.
pub(crate) fn program_reads_staging(
    graph: &StepGraphIr,
    prog: &veriengine_step::ProgramDecl,
) -> bool {
    for call in &prog.calls {
        for arg in &call.args {
            if let CallArg::Buffer { buf, .. } = arg
                && graph
                    .buf(*buf)
                    .is_some_and(|b| matches!(b.kind, BufferKind::Staging))
            {
                return true;
            }
        }
    }
    false
}

// ============================================================================
// Reusable Pinned Double-Buffered H2D Weight Loader
// ============================================================================

/// Reusable pair of NUMA-bound pinned host staging buffers and CUDA completion events shared
/// across all weight tensors during model load / in-place weight refresh.
pub(crate) struct WeightStagingPool {
    ctx: Arc<CudaContext>,
    buffers: Option<[PinnedHostBuffer; 2]>,
    events: [CudaEvent; 2],
}

impl WeightStagingPool {
    pub(crate) fn new(ctx: Arc<CudaContext>) -> Result<Self, CudaError> {
        let events = [
            CudaEvent::new(Arc::clone(&ctx))?,
            CudaEvent::new(Arc::clone(&ctx))?,
        ];
        Ok(Self {
            ctx,
            buffers: None,
            events,
        })
    }

    fn ensure_capacity(
        &mut self,
        requested_bytes: usize,
    ) -> Result<(&mut [PinnedHostBuffer; 2], &[CudaEvent; 2]), CudaError> {
        let cap = DEFAULT_STAGING_CHUNK_BYTES.min(requested_bytes.max(1));
        let needs_alloc = match &self.buffers {
            None => true,
            Some(bufs) => bufs[0].size_bytes() < cap,
        };
        if needs_alloc {
            let new_cap = cap.min(DEFAULT_STAGING_CHUNK_BYTES);
            let b0 = PinnedHostBuffer::alloc(Arc::clone(&self.ctx), new_cap)?;
            let b1 = PinnedHostBuffer::alloc(Arc::clone(&self.ctx), new_cap)?;
            self.buffers = Some([b0, b1]);
        }
        match self.buffers.as_mut() {
            Some(bufs) => Ok((bufs, &self.events)),
            None => Err(CudaError::cuda_driver(
                "WeightStagingPool::ensure_capacity",
                "allocated pinned staging buffers",
                "None",
                "internal staging pool allocation state invalid",
            )),
        }
    }
}

/// Destination descriptor for streaming a resolved [`WeightBind`] into a GPU buffer.
pub(crate) struct WeightBindTarget<'a> {
    pub(crate) buffer_name: &'a str,
    pub(crate) bind: &'a WeightBind,
    pub(crate) expected_dtype: DType,
    pub(crate) dst: &'a DeviceBuffer,
}

impl WeightStagingPool {
    /// Streams a resolved [`WeightBind`] into GPU `target.dst` via direct D2D (`DeviceTensors`) or
    /// multi-threaded `pread` + NUMA-pinned double-buffered H2D (`SafetensorsDir`).
    pub(crate) fn load_weight_bind(
        &mut self,
        stream: &CudaStream,
        target: WeightBindTarget<'_>,
        tensors: &dyn Tensors,
        ranks: &RankAssignment,
    ) -> Result<(), CudaError> {
        let WeightBindTarget {
            buffer_name,
            bind,
            expected_dtype,
            dst,
        } = target;
        let staging_pool = self;
        let host_tensors: &dyn HostTensors = tensors;
        let plan = resolve_weight_bind(
            buffer_name,
            bind,
            expected_dtype,
            dst.size_bytes() as u64,
            host_tensors,
            ranks,
        )?;

        if let Some(dev_tensors) = tensors.as_device_tensors() {
            let mut enqueued_d2d = false;
            for seg in &plan.segments {
                if let Err(err) = dev_tensors.copy_to_device_on_stream(
                    &seg.source_name,
                    seg.src_offset,
                    dst,
                    seg.dst_offset,
                    seg.len,
                    stream,
                ) {
                    if enqueued_d2d {
                        let _ = stream.synchronize();
                    }
                    return Err(err);
                }
                enqueued_d2d = true;
            }
            return stream.synchronize();
        }

        let chunk_cap = DEFAULT_STAGING_CHUNK_BYTES.min(plan.total_bytes.max(1));
        let (staging, events) = staging_pool.ensure_capacity(chunk_cap)?;
        let mut slot_in_flight = [false, false];
        let mut slot = 0usize;

        let mut sorted_segs = plan.segments;
        sorted_segs.sort_by_key(|s| s.dst_offset);

        let mut win_start = 0usize;
        let mut seg_cursor = 0usize;
        let transfer_res: Result<(), CudaError> = (|| {
            while win_start < plan.total_bytes {
                let win_end = (win_start + chunk_cap).min(plan.total_bytes);
                let win_len = win_end - win_start;

                if slot_in_flight[slot] {
                    events[slot].synchronize()?;
                    slot_in_flight[slot] = false;
                }

                let buf_slice = &mut staging[slot].as_mut_slice()[..win_len];
                let mut sub_ops: Vec<(&str, u64, usize, usize)> = Vec::new();
                let mut idx = seg_cursor;
                while idx < sorted_segs.len() {
                    let seg = &sorted_segs[idx];
                    let seg_end = seg.dst_offset + seg.len;
                    if seg_end <= win_start {
                        seg_cursor = idx + 1;
                        idx += 1;
                        continue;
                    }
                    if seg.dst_offset >= win_end {
                        break;
                    }
                    let ov_start = seg.dst_offset.max(win_start);
                    let ov_end = seg_end.min(win_end);
                    let src_delta = (ov_start - seg.dst_offset) as u64;
                    sub_ops.push((
                        seg.source_name.as_str(),
                        seg.src_offset + src_delta,
                        ov_start - win_start,
                        ov_end - ov_start,
                    ));
                    idx += 1;
                }

                read_disjoint_ops_to_host(host_tensors, &sub_ops, buf_slice)?;

                dst.copy_from_pinned_async(
                    win_start,
                    &staging[slot],
                    0,
                    win_len,
                    stream,
                    &format!("cuMemcpyHtoDAsync(weight `{buffer_name}`)"),
                )?;
                slot_in_flight[slot] = true;
                events[slot].record(stream)?;
                slot ^= 1;
                win_start = win_end;
            }
            Ok(())
        })();

        if transfer_res.is_err() {
            let _ = stream.synchronize();
            return transfer_res;
        }

        for (s, in_flight) in slot_in_flight.iter().enumerate() {
            if *in_flight && let Err(err) = events[s].synchronize() {
                let _ = stream.synchronize();
                return Err(err);
            }
        }
        Ok(())
    }
}
