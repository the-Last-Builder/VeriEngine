//! GPU weight loading (`Tensors` trait), in-memory `DeviceTensors` for direct D2D refresh,
//! and NUMA-pinned double-buffered H2D streaming over pure-CPU `makos-step` weight plans.

use std::collections::BTreeMap;
use std::sync::Arc;

pub use makos_step::{
    CopySegment, HostTensors, RankAssignment, ResolvedWeightPlan, SafetensorsDir, TensorMeta,
    materialize_plan_to_host, resolve_weight_bind, write_safetensors,
};
use makos_step::{DType, Diagnostic, WeightBind, checked_shape_product, read_disjoint_ops_to_host};

use crate::error::CudaError;
use crate::memory::{CudaEvent, CudaStream, DeviceBuffer, PinnedHostBuffer};
use crate::sys::CudaContext;

/// Default pinned double-buffer chunk size (4 MiB per staging slot).
const DEFAULT_STAGING_CHUNK_BYTES: usize = 4 * 1024 * 1024;

/// Model-agnostic GPU weight source accepted by [`crate::Engine::load`] and weight refresh APIs.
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

    /// Enqueues a direct device-to-device copy of `len` bytes starting at `byte_offset` into
    /// resident device address `dst_dev_ptr` on `stream`.
    pub(crate) fn copy_to_device_on_stream(
        &self,
        name: &str,
        byte_offset: u64,
        dst_dev_ptr: u64,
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
        if len == 0 {
            return Ok(());
        }
        self.ctx.bind_current()?;
        // SAFETY: `[buf.device_ptr() + byte_offset, +len)` is within `buf`, `dst_dev_ptr`
        // is caller-validated resident device memory of at least `len` bytes, and `stream` is
        // a valid live `CudaStream` on `self.ctx`.
        let rc = unsafe {
            (self.ctx.driver().cuMemcpyDtoDAsync)(
                dst_dev_ptr,
                buf.device_ptr() + byte_offset,
                len,
                stream.raw(),
            )
        };
        self.ctx
            .driver()
            .check(rc, "cuMemcpyDtoDAsync(DeviceTensors)")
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
        buf.copy_to_host(off, dst).map_err(|err| {
            Diagnostic::new(
                err.category,
                err.subject,
                err.expected,
                err.actual,
                err.message,
            )
        })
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
// Reusable Pinned Double-Buffered H2D Weight Loader
// ============================================================================

/// Reusable pair of NUMA-bound pinned host staging buffers and CUDA completion events shared
/// across all weight tensors during model load / in-place weight refresh so large checkpoints
/// avoid per-tensor `mmap` / `cuMemHostRegister_v2` / `cuMemHostUnregister` churn.
pub(crate) struct WeightStagingPool {
    ctx: Arc<CudaContext>,
    buffers: Option<[PinnedHostBuffer; 2]>,
    events: [CudaEvent; 2],
}

impl WeightStagingPool {
    /// Creates an empty reusable staging pool bound to `ctx` (allocates pinned buffers lazily on
    /// first H2D use, so pure `DeviceTensors` D2D refreshes allocate zero pinned host memory).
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

/// Streams a resolved [`WeightBind`] into GPU `dst` using either the zero-disk `DeviceTensors`
/// direct D2D fast path or a **multi-threaded `pread` + NUMA-pinned double-buffered H2D pipeline**,
/// reusing caller-supplied [`WeightStagingPool`] pinned staging buffers across multiple weight
/// tensors to avoid repeated host pinning overhead.
#[allow(clippy::too_many_arguments)]
pub(crate) fn load_weight_bind_to_device_with_staging(
    ctx: &Arc<CudaContext>,
    stream: &CudaStream,
    staging_pool: &mut WeightStagingPool,
    buffer_name: &str,
    bind: &WeightBind,
    expected_dtype: DType,
    dst: &DeviceBuffer,
    tensors: &dyn Tensors,
    ranks: &RankAssignment,
) -> Result<(), CudaError> {
    let host_tensors: &dyn HostTensors = tensors;
    let plan = resolve_weight_bind(
        buffer_name,
        bind,
        expected_dtype,
        dst.size_bytes() as u64,
        host_tensors,
        ranks,
    )?;

    // Fast path: direct D2D copy for device-resident tensor sources (e.g., RL refresh).
    // Drain `stream` on error so caller-owned source device buffers are never freed mid-copy.
    if let Some(dev_tensors) = tensors.as_device_tensors() {
        let mut enqueued_d2d = false;
        for seg in &plan.segments {
            if let Err(err) = dev_tensors.copy_to_device_on_stream(
                &seg.source_name,
                seg.src_offset,
                dst.device_ptr() + seg.dst_offset as u64,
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

    // Standard path: reusable NUMA-pinned double-buffered H2D overlapped with multi-threaded `pread`.
    let chunk_cap = DEFAULT_STAGING_CHUNK_BYTES.min(plan.total_bytes.max(1));
    let (staging, events) = staging_pool.ensure_capacity(chunk_cap)?;
    let mut slot_in_flight = [false, false];
    let mut slot = 0usize;

    // Group copy segments into contiguous destination windows of at most `chunk_cap` bytes.
    let mut sorted_segs = plan.segments;
    sorted_segs.sort_by_key(|s| s.dst_offset);

    let mut win_start = 0usize;
    let mut seg_cursor = 0usize;
    let transfer_res: Result<(), CudaError> = (|| {
        while win_start < plan.total_bytes {
            let win_end = (win_start + chunk_cap).min(plan.total_bytes);
            let win_len = win_end - win_start;

            // Wait only for the staging slot we are about to refill (overlapping with the other slot's H2D!).
            if slot_in_flight[slot] {
                events[slot].synchronize()?;
                slot_in_flight[slot] = false;
            }

            let buf_slice = &mut staging[slot].as_mut_slice()[..win_len];
            // Collect sub-segments overlapping `[win_start, win_end)`.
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

            ctx.bind_current()?;
            // SAFETY: `dst.device_ptr() + win_start` is within `dst` (`win_end <= dst.size_bytes()`),
            // `staging[slot]` is page-locked host memory kept alive until `events[slot].synchronize()`
            // (including on all error paths before `staging_pool` is reused or dropped), and `stream`
            // is live on `ctx`.
            let rc = unsafe {
                (ctx.driver().cuMemcpyHtoDAsync)(
                    dst.device_ptr() + win_start as u64,
                    staging[slot].as_ptr() as *const std::ffi::c_void,
                    win_len,
                    stream.raw(),
                )
            };
            ctx.driver()
                .check(rc, &format!("cuMemcpyHtoDAsync(weight `{buffer_name}`)"))?;
            // Mark slot in flight immediately after enqueuing DMA so even if `record` fails below,
            // the post-loop cleanup synchronizes the stream before freeing or reusing `staging`.
            slot_in_flight[slot] = true;
            events[slot].record(stream)?;
            slot ^= 1;
            win_start = win_end;
        }
        Ok(())
    })();

    // Always drain every in-flight DMA before returning so `staging_pool` buffers are safe to
    // reuse or drop immediately, even on error paths.
    if transfer_res.is_err() {
        let _ = stream.synchronize();
        return transfer_res;
    }

    for (s, in_flight) in slot_in_flight.iter().enumerate() {
        if *in_flight {
            events[s].synchronize()?;
        }
    }
    Ok(())
}
