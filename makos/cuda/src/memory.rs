//! RAII GPU device memory, permanent fixed-address CUDA VMM state pools,
//! NUMA-bound pinned host buffers, streams, and events.

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::Arc;

use makos_pool::{
    CopyPlan, PagedFrameLayout, PagedPlaneLayout, PerSeqFrameLayout, PerSeqPlaneLayout, StateSpec,
};
use makos_step::StateKind;

use crate::error::CudaError;
use crate::sys::{
    CU_EVENT_DISABLE_TIMING, CU_MEM_ACCESS_FLAGS_PROT_READWRITE, CU_MEM_ALLOC_GRANULARITY_MINIMUM,
    CU_MEM_LOCATION_TYPE_DEVICE, CU_MEMHOSTALLOC_PORTABLE, CU_MEMHOSTREGISTER_PORTABLE,
    CU_STREAM_NON_BLOCKING, CUdeviceptr, CUevent, CUmemAccessDesc, CUmemAllocationProp,
    CUmemGenericAllocationHandle, CUmemLocation, CUstream, CudaContext,
};

// Linux `mbind` constants for best-effort local-NUMA pinned staging binding.
const MPOL_PREFERRED: libc::c_int = 1;

fn ensure_same_device(
    lhs: &CudaContext,
    rhs: &CudaContext,
    subject: &str,
) -> Result<(), CudaError> {
    if lhs.device_ordinal() != rhs.device_ordinal() {
        return Err(CudaError::caller_api(
            subject,
            format!("CUDA device {}", lhs.device_ordinal()),
            format!("CUDA device {}", rhs.device_ordinal()),
            "cross-device CUDA handle passed to single-device operation",
        ));
    }
    Ok(())
}

// ============================================================================
// Streams & Events
// ============================================================================

/// Non-blocking CUDA stream owned by a [`CudaContext`].
pub(crate) struct CudaStream {
    ctx: Arc<CudaContext>,
    raw: CUstream,
}

// SAFETY: `CUstream` handles may be transferred across threads; synchronization is explicitly
// coordinated by the caller via events and `synchronize()`.
unsafe impl Send for CudaStream {}

impl CudaStream {
    /// Creates a new `CU_STREAM_NON_BLOCKING` stream on `ctx`.
    pub(crate) fn new(ctx: Arc<CudaContext>) -> Result<Self, CudaError> {
        let raw = {
            let _lifecycle = ctx.lock_context_lifecycle();
            ctx.bind_current()?;
            let mut raw: CUstream = std::ptr::null_mut();
            // SAFETY: `raw` is a valid aligned out-pointer and `ctx` is current on this thread.
            let rc = unsafe { (ctx.driver().cuStreamCreate)(&mut raw, CU_STREAM_NON_BLOCKING) };
            ctx.driver().check(rc, "cuStreamCreate")?;
            raw
        };
        Ok(Self { ctx, raw })
    }

    /// Raw CUDA driver stream handle.
    pub(crate) fn raw(&self) -> CUstream {
        self.raw
    }

    /// Blocks the calling thread until all enqueued operations on this stream complete.
    pub(crate) fn synchronize(&self) -> Result<(), CudaError> {
        self.ctx.bind_current()?;
        // SAFETY: `self.raw` is a valid non-null stream owned by `self`.
        let rc = unsafe { (self.ctx.driver().cuStreamSynchronize)(self.raw) };
        self.ctx.driver().check(rc, "cuStreamSynchronize")
    }

    /// Enqueues a stream-side wait on `event` without blocking the host thread.
    pub(crate) fn wait_event(&self, event: &CudaEvent) -> Result<(), CudaError> {
        ensure_same_device(&self.ctx, &event.ctx, "CudaStream::wait_event")?;
        self.ctx.bind_current()?;
        // SAFETY: Both `self.raw` and `event.raw` are valid live CUDA handles on the same context.
        let rc = unsafe { (self.ctx.driver().cuStreamWaitEvent)(self.raw, event.raw, 0) };
        self.ctx.driver().check(rc, "cuStreamWaitEvent")
    }

    /// Enqueues a stream-side wait on an externally owned `CUevent` handle (cast to `usize`,
    /// e.g. from `CopyPlan.wait_events`).
    pub(crate) fn wait_raw_event(&self, raw_event: usize) -> Result<(), CudaError> {
        if raw_event == 0 {
            return Ok(());
        }
        self.ctx.bind_current()?;
        // SAFETY: Caller supplies a live `CUevent` handle recorded on the same device context
        // (such as a `VeriCache` `Sealing` page writer event); `0` is handled above.
        let rc =
            unsafe { (self.ctx.driver().cuStreamWaitEvent)(self.raw, raw_event as CUevent, 0) };
        self.ctx
            .driver()
            .check(rc, "cuStreamWaitEvent(external_raw_event)")
    }
}

impl Drop for CudaStream {
    fn drop(&mut self) {
        let _lifecycle = self.ctx.lock_context_lifecycle();
        if self.ctx.bind_current().is_ok() {
            // SAFETY: `self.raw` was created by `cuStreamCreate` and is destroyed exactly once here.
            unsafe {
                let _ = (self.ctx.driver().cuStreamDestroy)(self.raw);
            }
        }
    }
}

/// Lightweight CUDA event (`CU_EVENT_DISABLE_TIMING`) for cross-lane ordering and async sync.
pub(crate) struct CudaEvent {
    ctx: Arc<CudaContext>,
    raw: CUevent,
}

// SAFETY: `CUevent` handles can be transferred across threads safely.
unsafe impl Send for CudaEvent {}

impl CudaEvent {
    /// Creates a new lightweight event with timing disabled.
    pub(crate) fn new(ctx: Arc<CudaContext>) -> Result<Self, CudaError> {
        let raw = {
            let _lifecycle = ctx.lock_context_lifecycle();
            ctx.bind_current()?;
            let mut raw: CUevent = std::ptr::null_mut();
            // SAFETY: `raw` is a valid stack out-pointer and `ctx` is current.
            let rc = unsafe { (ctx.driver().cuEventCreate)(&mut raw, CU_EVENT_DISABLE_TIMING) };
            ctx.driver().check(rc, "cuEventCreate")?;
            raw
        };
        Ok(Self { ctx, raw })
    }

    /// Records this event onto `stream`.
    pub(crate) fn record(&self, stream: &CudaStream) -> Result<(), CudaError> {
        ensure_same_device(&self.ctx, &stream.ctx, "CudaEvent::record")?;
        self.ctx.bind_current()?;
        // SAFETY: `self.raw` and `stream.raw` are valid live CUDA handles on `self.ctx`.
        let rc = unsafe { (self.ctx.driver().cuEventRecord)(self.raw, stream.raw) };
        self.ctx.driver().check(rc, "cuEventRecord")
    }

    /// Blocks the calling thread until this event completes on the GPU.
    pub(crate) fn synchronize(&self) -> Result<(), CudaError> {
        self.ctx.bind_current()?;
        // SAFETY: `self.raw` is a valid live CUDA event owned by `self`.
        let rc = unsafe { (self.ctx.driver().cuEventSynchronize)(self.raw) };
        self.ctx.driver().check(rc, "cuEventSynchronize")
    }
}

impl Drop for CudaEvent {
    fn drop(&mut self) {
        let _lifecycle = self.ctx.lock_context_lifecycle();
        if self.ctx.bind_current().is_ok() {
            // SAFETY: `self.raw` was created by `cuEventCreate` and is destroyed exactly once here.
            unsafe {
                let _ = (self.ctx.driver().cuEventDestroy)(self.raw);
            }
        }
    }
}

// ============================================================================
// Standard Device Buffer (`cuMemAlloc_v2`)
// ============================================================================

/// RAII fixed-size GPU device memory allocation (`cuMemAlloc_v2` / `cuMemFree_v2`).
pub struct DeviceBuffer {
    ctx: Arc<CudaContext>,
    ptr: CUdeviceptr,
    size_bytes: usize,
}

// SAFETY: `CUdeviceptr` is an opaque 64-bit GPU virtual address valid across threads bound to `ctx`.
unsafe impl Send for DeviceBuffer {}
// SAFETY: Shared references only inspect immutable address/size metadata or issue driver API calls.
unsafe impl Sync for DeviceBuffer {}

impl DeviceBuffer {
    /// Allocates `size_bytes` bytes (`>= 1`) of zero-initialized device memory on `ctx`.
    pub(crate) fn alloc_zeroed(
        ctx: Arc<CudaContext>,
        size_bytes: usize,
    ) -> Result<Self, CudaError> {
        if size_bytes == 0 {
            return Err(CudaError::caller_api(
                "DeviceBuffer::alloc_zeroed",
                "size_bytes >= 1",
                "0",
                "device buffer allocation size must be positive",
            ));
        }
        let ptr = {
            let _lifecycle = ctx.lock_context_lifecycle();
            ctx.bind_current()?;
            let mut ptr: CUdeviceptr = 0;
            // SAFETY: `ptr` is a valid aligned out-pointer and `size_bytes >= 1`.
            let rc = unsafe { (ctx.driver().cuMemAlloc)(&mut ptr, size_bytes) };
            ctx.driver()
                .check(rc, &format!("cuMemAlloc({size_bytes} bytes)"))?;
            ptr
        };
        let zero_res = ctx.with_util_stream("DeviceBuffer::alloc_zeroed", |stream| {
            // SAFETY: `ptr` is a freshly allocated valid device range of `size_bytes` bytes and
            // `stream` is this context's live non-blocking utility stream.
            let rc = unsafe { (ctx.driver().cuMemsetD8Async)(ptr, 0, size_bytes, stream) };
            ctx.driver()
                .check(rc, "cuMemsetD8Async(DeviceBuffer::alloc_zeroed)")
        });
        if let Err(err) = zero_res {
            let _lifecycle = ctx.lock_context_lifecycle();
            let _ = ctx.bind_current();
            // SAFETY: Free the allocation we just created before propagating error.
            unsafe {
                let _ = (ctx.driver().cuMemFree)(ptr);
            }
            return Err(err);
        }
        Ok(Self {
            ctx,
            ptr,
            size_bytes,
        })
    }

    /// Permanent GPU device virtual address of this allocation.
    pub fn device_ptr(&self) -> u64 {
        self.ptr
    }

    /// Allocated capacity in bytes.
    pub fn size_bytes(&self) -> usize {
        self.size_bytes
    }

    /// Synchronously uploads `src` bytes into `[byte_offset..byte_offset + src.len())`.
    pub(crate) fn copy_from_host(&self, byte_offset: usize, src: &[u8]) -> Result<(), CudaError> {
        let end = byte_offset.checked_add(src.len()).ok_or_else(|| {
            CudaError::caller_api(
                "DeviceBuffer::copy_from_host",
                "in-bounds offset",
                "overflow",
                "offset overflow",
            )
        })?;
        if end > self.size_bytes {
            return Err(CudaError::caller_api(
                "DeviceBuffer::copy_from_host",
                format!("<= {} bytes", self.size_bytes),
                format!("{byte_offset} + {} bytes", src.len()),
                "host-to-device copy exceeds device buffer capacity",
            ));
        }
        if src.is_empty() {
            return Ok(());
        }
        self.ctx
            .with_util_stream("DeviceBuffer::copy_from_host", |stream| {
                // SAFETY: `self.ptr + byte_offset` is within `[self.ptr, self.ptr + self.size_bytes)`,
                // `src` remains valid until `with_util_stream` synchronizes `stream`.
                let rc = unsafe {
                    (self.ctx.driver().cuMemcpyHtoDAsync)(
                        self.ptr + byte_offset as u64,
                        src.as_ptr() as *const c_void,
                        src.len(),
                        stream,
                    )
                };
                self.ctx.driver().check(rc, "cuMemcpyHtoDAsync")
            })
    }

    /// Synchronously downloads `[byte_offset..byte_offset + dst.len())` into `dst`.
    pub(crate) fn copy_to_host(&self, byte_offset: usize, dst: &mut [u8]) -> Result<(), CudaError> {
        let end = byte_offset.checked_add(dst.len()).ok_or_else(|| {
            CudaError::caller_api(
                "DeviceBuffer::copy_to_host",
                "in-bounds offset",
                "overflow",
                "offset overflow",
            )
        })?;
        if end > self.size_bytes {
            return Err(CudaError::caller_api(
                "DeviceBuffer::copy_to_host",
                format!("<= {} bytes", self.size_bytes),
                format!("{byte_offset} + {} bytes", dst.len()),
                "device-to-host copy exceeds device buffer capacity",
            ));
        }
        if dst.is_empty() {
            return Ok(());
        }
        self.ctx
            .with_util_stream("DeviceBuffer::copy_to_host", |stream| {
                // SAFETY: `self.ptr + byte_offset` is within bounds and `dst` remains valid until
                // `with_util_stream` synchronizes `stream`.
                let rc = unsafe {
                    (self.ctx.driver().cuMemcpyDtoHAsync)(
                        dst.as_mut_ptr() as *mut c_void,
                        self.ptr + byte_offset as u64,
                        dst.len(),
                        stream,
                    )
                };
                self.ctx.driver().check(rc, "cuMemcpyDtoHAsync")
            })
    }

    /// Uploads `src` into `[byte_offset..byte_offset + src.len())` ordered strictly on `stream`
    /// and synchronizes `stream` before returning so the transfer is both safe for borrowed host
    /// memory and ordered ahead of subsequent work on non-blocking `stream`.
    pub(crate) fn copy_from_host_on_stream(
        &self,
        byte_offset: usize,
        src: &[u8],
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let end = byte_offset.checked_add(src.len()).ok_or_else(|| {
            CudaError::caller_api(
                "DeviceBuffer::copy_from_host_on_stream",
                "in-bounds offset",
                "overflow",
                "offset overflow",
            )
        })?;
        if end > self.size_bytes {
            return Err(CudaError::caller_api(
                "DeviceBuffer::copy_from_host_on_stream",
                format!("<= {} bytes", self.size_bytes),
                format!("{byte_offset} + {} bytes", src.len()),
                "host-to-device copy exceeds device buffer capacity",
            ));
        }
        if src.is_empty() {
            return Ok(());
        }
        ensure_same_device(
            &self.ctx,
            &stream.ctx,
            "DeviceBuffer::copy_from_host_on_stream",
        )?;
        self.ctx.bind_current()?;
        // SAFETY: `self.ptr + byte_offset` is within `[self.ptr, self.ptr + self.size_bytes)`,
        // `src` remains valid until `stream.synchronize()` completes below, and `stream` is live.
        let rc = unsafe {
            (self.ctx.driver().cuMemcpyHtoDAsync)(
                self.ptr + byte_offset as u64,
                src.as_ptr() as *const c_void,
                src.len(),
                stream.raw(),
            )
        };
        self.ctx.driver().check(rc, "cuMemcpyHtoDAsync")?;
        stream.synchronize()
    }

    /// Downloads `[byte_offset..byte_offset + dst.len())` into `dst` ordered strictly on `stream`
    /// and synchronizes `stream` before returning.
    pub(crate) fn copy_to_host_on_stream(
        &self,
        byte_offset: usize,
        dst: &mut [u8],
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let end = byte_offset.checked_add(dst.len()).ok_or_else(|| {
            CudaError::caller_api(
                "DeviceBuffer::copy_to_host_on_stream",
                "in-bounds offset",
                "overflow",
                "offset overflow",
            )
        })?;
        if end > self.size_bytes {
            return Err(CudaError::caller_api(
                "DeviceBuffer::copy_to_host_on_stream",
                format!("<= {} bytes", self.size_bytes),
                format!("{byte_offset} + {} bytes", dst.len()),
                "device-to-host copy exceeds device buffer capacity",
            ));
        }
        if dst.is_empty() {
            return Ok(());
        }
        ensure_same_device(
            &self.ctx,
            &stream.ctx,
            "DeviceBuffer::copy_to_host_on_stream",
        )?;
        self.ctx.bind_current()?;
        // SAFETY: `self.ptr + byte_offset` is within bounds, `dst` remains valid until
        // `stream.synchronize()` completes below, and `stream` is live.
        let rc = unsafe {
            (self.ctx.driver().cuMemcpyDtoHAsync)(
                dst.as_mut_ptr() as *mut c_void,
                self.ptr + byte_offset as u64,
                dst.len(),
                stream.raw(),
            )
        };
        self.ctx.driver().check(rc, "cuMemcpyDtoHAsync")?;
        stream.synchronize()
    }

    /// Zero-fills this entire device buffer asynchronously on `stream`.
    pub(crate) fn zero_on_stream(&self, stream: &CudaStream) -> Result<(), CudaError> {
        self.fill_byte_on_stream(0, stream)
    }

    /// Fills this entire device buffer with `byte_value` asynchronously on `stream`.
    pub(crate) fn fill_byte_on_stream(
        &self,
        byte_value: u8,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        ensure_same_device(&self.ctx, &stream.ctx, "DeviceBuffer::fill_byte_on_stream")?;
        self.ctx.bind_current()?;
        // SAFETY: `self.ptr` points to `self.size_bytes` valid allocated device bytes and `stream`
        // is a live stream on `self.ctx`.
        let rc = unsafe {
            (self.ctx.driver().cuMemsetD8Async)(self.ptr, byte_value, self.size_bytes, stream.raw())
        };
        self.ctx
            .driver()
            .check(rc, "cuMemsetD8Async(DeviceBuffer::fill_byte_on_stream)")
    }
}

impl Drop for DeviceBuffer {
    fn drop(&mut self) {
        let _lifecycle = self.ctx.lock_context_lifecycle();
        if self.ctx.bind_current().is_ok() {
            // SAFETY: `self.ptr` was allocated by `cuMemAlloc_v2` and is freed exactly once here.
            unsafe {
                let _ = (self.ctx.driver().cuMemFree)(self.ptr);
            }
        }
    }
}

// ============================================================================
// Permanent Fixed-Address CUDA VMM State Pool
// ============================================================================

/// Layout metadata for one fixed-address persistent state pool allocated with CUDA VMM.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VmmStateLayout {
    /// Page-First merged frame pool storing all `StateKind::Paged` planes of a model in
    /// contiguous 4096 B-aligned frames with 128 B per-plane offsets.
    Paged {
        tokens_per_page: u32,
        frame_size: usize,
        total_pages: u32,
        planes: BTreeMap<String, PagedPlaneLayout>,
    },
    PerSeq {
        frame_size: usize,
        total_slots: u32,
        planes: BTreeMap<String, PerSeqPlaneLayout>,
    },
    Fixed {
        bytes: usize,
    },
}

/// Persistent GPU state pool allocated via CUDA VMM (`cuMemAddressReserve` + `cuMemCreate` +
/// `cuMemMap` + `cuMemSetAccess`) at a **permanent fixed device virtual address**.
///
/// The mapping is established once at load time and never remapped at runtime, preserving
/// CUDA Graph, TMA descriptor, and future cross-process Fabric / RDMA address stability.
pub struct VmmStatePool {
    ctx: Arc<CudaContext>,
    name: String,
    kind: StateKind,
    layout: VmmStateLayout,
    base_ptr: CUdeviceptr,
    reserved_bytes: usize,
    logical_bytes: usize,
    phys_handle: CUmemGenericAllocationHandle,
}

// SAFETY: Permanent VMM device pointer and handle are valid across threads bound to `ctx`.
unsafe impl Send for VmmStatePool {}
// SAFETY: Shared references read immutable layout/address fields or issue CUDA driver copies.
unsafe impl Sync for VmmStatePool {}

impl VmmStatePool {
    /// Allocates one permanent fixed-address Page-First merged CUDA VMM pool covering all
    /// declared `StateKind::Paged` planes in `paged_layout`.
    pub(crate) fn allocate_paged_merged(
        ctx: Arc<CudaContext>,
        name: impl Into<String>,
        paged_layout: PagedFrameLayout,
        total_pages: u32,
    ) -> Result<Self, CudaError> {
        let name = name.into();
        if total_pages == 0 {
            return Err(CudaError::caller_api(
                format!("states.{name}.total_pages"),
                ">= 1",
                "0",
                "paged VMM state pool requires at least 1 page",
            ));
        }
        let logical_bytes = paged_layout
            .frame_size
            .checked_mul(total_pages as usize)
            .ok_or_else(|| {
                CudaError::caller_api(
                    format!("states.{name}"),
                    "total merged paged state bytes fitting in usize",
                    "overflow",
                    "merged paged state pool total byte size overflow",
                )
            })?;
        let total_bpt: u64 = paged_layout
            .planes
            .values()
            .fold(0u64, |acc, p| acc.saturating_add(p.bytes_per_token));
        let kind = StateKind::Paged {
            bytes_per_token: total_bpt.max(1),
            tokens_per_page: paged_layout.tokens_per_page,
        };
        let layout = VmmStateLayout::Paged {
            tokens_per_page: paged_layout.tokens_per_page,
            frame_size: paged_layout.frame_size,
            total_pages,
            planes: paged_layout.planes,
        };
        Self::allocate_vmm_region(ctx, name, kind, layout, logical_bytes)
    }

    /// Allocates one permanent fixed-address merged CUDA VMM pool covering all declared
    /// `StateKind::PerSeq` planes in `per_seq_layout` (slot `0` permanently reserved & zeroed).
    pub(crate) fn allocate_per_seq_merged(
        ctx: Arc<CudaContext>,
        name: impl Into<String>,
        per_seq_layout: PerSeqFrameLayout,
        total_slots: u32,
    ) -> Result<Self, CudaError> {
        let name = name.into();
        if total_slots < 2 {
            return Err(CudaError::caller_api(
                format!("states.{name}.total_slots"),
                ">= 2 (slot 0 permanently reserved)",
                total_slots.to_string(),
                "PerSeq VMM state pool requires total_slots >= 2",
            ));
        }
        let logical_bytes = per_seq_layout
            .frame_size
            .checked_mul(total_slots as usize)
            .ok_or_else(|| {
                CudaError::caller_api(
                    format!("states.{name}"),
                    "total merged per-seq state bytes fitting in usize",
                    "overflow",
                    "merged per-seq state pool total byte size overflow",
                )
            })?;
        let kind = StateKind::PerSeq {
            bytes_per_seq: per_seq_layout.frame_size as u64,
        };
        let layout = VmmStateLayout::PerSeq {
            frame_size: per_seq_layout.frame_size,
            total_slots,
            planes: per_seq_layout.planes,
        };
        Self::allocate_vmm_region(ctx, name, kind, layout, logical_bytes)
    }

    /// Allocates a permanent fixed-address CUDA VMM state pool for `kind` with the requested
    /// capacity (`total_pages` for `Paged`, `total_slots` for `PerSeq`, ignored for `Fixed`).
    pub(crate) fn allocate(
        ctx: Arc<CudaContext>,
        name: impl Into<String>,
        kind: StateKind,
        total_pages: u32,
        total_slots: u32,
    ) -> Result<Self, CudaError> {
        let name = name.into();
        match kind {
            StateKind::Paged {
                bytes_per_token,
                tokens_per_page,
            } => {
                let spec = StateSpec::Paged {
                    name: name.clone(),
                    bytes_per_token,
                    tokens_per_page,
                };
                let paged_layout = PagedFrameLayout::from_specs(&[spec])
                    .map_err(|err| {
                        CudaError::verify(
                            format!("states.{name}"),
                            "valid Paged state spec",
                            err.to_string(),
                            "invalid Paged state spec for VMM allocation",
                        )
                    })?
                    .ok_or_else(|| {
                        CudaError::verify(
                            format!("states.{name}"),
                            "non-empty PagedFrameLayout",
                            "None",
                            "failed to construct PagedFrameLayout for Paged state",
                        )
                    })?;
                Self::allocate_paged_merged(ctx, name, paged_layout, total_pages)
            }
            StateKind::PerSeq { bytes_per_seq } => {
                let spec = StateSpec::PerSeq {
                    name: name.clone(),
                    bytes_per_seq,
                };
                let per_seq_layout = PerSeqFrameLayout::from_specs(&[spec])
                    .map_err(|err| {
                        CudaError::verify(
                            format!("states.{name}"),
                            "valid PerSeq state spec",
                            err.to_string(),
                            "invalid PerSeq state spec for VMM allocation",
                        )
                    })?
                    .ok_or_else(|| {
                        CudaError::verify(
                            format!("states.{name}"),
                            "non-empty PerSeqFrameLayout",
                            "None",
                            "failed to construct PerSeqFrameLayout for PerSeq state",
                        )
                    })?;
                Self::allocate_per_seq_merged(ctx, name, per_seq_layout, total_slots)
            }
            StateKind::Fixed { bytes } => {
                let b = usize::try_from(bytes).map_err(|_| {
                    CudaError::verify(
                        format!("states.{name}"),
                        "bytes fitting in usize",
                        bytes.to_string(),
                        "Fixed state bytes exceeds usize",
                    )
                })?;
                Self::allocate_vmm_region(ctx, name, kind, VmmStateLayout::Fixed { bytes: b }, b)
            }
        }
    }

    fn allocate_vmm_region(
        ctx: Arc<CudaContext>,
        name: String,
        kind: StateKind,
        layout: VmmStateLayout,
        logical_bytes: usize,
    ) -> Result<Self, CudaError> {
        if !ctx.vmm_supported() {
            return Err(CudaError::cuda_driver(
                format!("VmmStatePool({name})"),
                "CUDA Virtual Memory Management support",
                "unsupported on active device",
                "device does not support CUDA VMM fixed-address state pools",
            ));
        }

        let driver = ctx.driver();
        let (base_ptr, reserved_bytes, phys_handle) = {
            let _lifecycle = ctx.lock_context_lifecycle();
            ctx.bind_current()?;
            let prop = CUmemAllocationProp::pinned_device_vmm(
                ctx.device_ordinal(),
                ctx.gdr_vmm_supported(),
            );
            let mut granularity: usize = 0;
            // SAFETY: `granularity` and `prop` are valid stack values for `cuMemGetAllocationGranularity`.
            let rc = unsafe {
                (driver.cuMemGetAllocationGranularity)(
                    &mut granularity,
                    &prop,
                    CU_MEM_ALLOC_GRANULARITY_MINIMUM,
                )
            };
            driver.check(rc, "cuMemGetAllocationGranularity")?;
            if granularity == 0 {
                return Err(CudaError::cuda_driver(
                    format!("VmmStatePool({name})"),
                    "granularity >= 1",
                    "0",
                    "CUDA VMM returned zero allocation granularity",
                ));
            }

            let reserved_bytes = logical_bytes
                .max(1)
                .checked_next_multiple_of(granularity)
                .ok_or_else(|| {
                    CudaError::caller_api(
                        format!("VmmStatePool({name})"),
                        "VMM reservation size fitting in usize",
                        format!("logical_bytes={logical_bytes}, granularity={granularity}"),
                        "VMM state pool aligned reservation size overflows usize",
                    )
                })?;
            let mut base_ptr: CUdeviceptr = 0;
            // SAFETY: Reserving an aligned virtual address range of `reserved_bytes` bytes.
            let rc = unsafe {
                (driver.cuMemAddressReserve)(&mut base_ptr, reserved_bytes, granularity, 0, 0)
            };
            driver.check(rc, &format!("cuMemAddressReserve({reserved_bytes})"))?;

            let mut phys_handle: CUmemGenericAllocationHandle = 0;
            // SAFETY: Allocating `reserved_bytes` of pinned device physical memory via VMM.
            let rc = unsafe { (driver.cuMemCreate)(&mut phys_handle, reserved_bytes, &prop, 0) };
            if let Err(err) = driver.check(rc, &format!("cuMemCreate({reserved_bytes})")) {
                // SAFETY: Free reserved VA range on failure.
                unsafe {
                    let _ = (driver.cuMemAddressFree)(base_ptr, reserved_bytes);
                }
                return Err(err);
            }

            // SAFETY: `base_ptr` and `phys_handle` are both `reserved_bytes` aligned to `granularity`.
            let rc = unsafe { (driver.cuMemMap)(base_ptr, reserved_bytes, 0, phys_handle, 0) };
            if let Err(err) = driver.check(rc, "cuMemMap") {
                release_vmm_allocation(driver, base_ptr, reserved_bytes, phys_handle, false);
                return Err(err);
            }

            let access = CUmemAccessDesc {
                location: CUmemLocation {
                    r#type: CU_MEM_LOCATION_TYPE_DEVICE,
                    id: ctx.device_ordinal(),
                },
                flags: CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
            };
            // SAFETY: Granting RW access to the mapped `[base_ptr, base_ptr + reserved_bytes)` range.
            let rc = unsafe { (driver.cuMemSetAccess)(base_ptr, reserved_bytes, &access, 1) };
            if let Err(err) = driver.check(rc, "cuMemSetAccess") {
                release_vmm_allocation(driver, base_ptr, reserved_bytes, phys_handle, true);
                return Err(err);
            }
            (base_ptr, reserved_bytes, phys_handle)
        };

        // Zero-initialize the logical region on the non-blocking utility stream (guaranteeing
        // PerSeq reserved slot 0 starts zeroed without disturbing concurrent Graph captures).
        let zero_res = ctx.with_util_stream("VmmStatePool::allocate", |stream| {
            // SAFETY: `[base_ptr, base_ptr + logical_bytes)` is mapped RW on the active device.
            let rc = unsafe { (driver.cuMemsetD8Async)(base_ptr, 0, logical_bytes, stream) };
            driver.check(rc, "cuMemsetD8Async(VmmStatePool)")
        });
        if let Err(err) = zero_res {
            let _lifecycle = ctx.lock_context_lifecycle();
            let _ = ctx.bind_current();
            release_vmm_allocation(driver, base_ptr, reserved_bytes, phys_handle, true);
            return Err(err);
        }

        Ok(Self {
            ctx,
            name,
            kind,
            layout,
            base_ptr,
            reserved_bytes,
            logical_bytes,
            phys_handle,
        })
    }

    /// Declared state name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Declared state specification kind.
    pub fn kind(&self) -> &StateKind {
        &self.kind
    }

    /// Concrete VMM layout metadata.
    pub fn layout(&self) -> &VmmStateLayout {
        &self.layout
    }

    /// Permanent fixed GPU virtual base address (never changes for the lifetime of this pool).
    pub fn base_ptr(&self) -> u64 {
        self.base_ptr
    }

    /// Reserved VMM byte size (rounded up to hardware granularity).
    pub fn reserved_bytes(&self) -> usize {
        self.reserved_bytes
    }

    /// Logical state capacity in bytes.
    pub fn logical_bytes(&self) -> usize {
        self.logical_bytes
    }

    /// Returns `(device_ptr, frame_size)` for merged physical frame `page_id` on a `Paged` pool.
    pub fn page_span(&self, page_id: u32) -> Result<(u64, usize), CudaError> {
        match self.layout {
            VmmStateLayout::Paged {
                frame_size,
                total_pages,
                ..
            } => {
                if page_id >= total_pages {
                    return Err(CudaError::caller_api(
                        format!("states.{}.page_id", self.name),
                        format!("0..{total_pages}"),
                        page_id.to_string(),
                        "page_id out of bounds for VMM state pool",
                    ));
                }
                let off = (page_id as u64).saturating_mul(frame_size as u64);
                Ok((self.base_ptr + off, frame_size))
            }
            _ => Err(CudaError::caller_api(
                format!("states.{}", self.name),
                "StateKind::Paged",
                format!("{:?}", self.kind),
                "page_span is only valid for Paged state pools",
            )),
        }
    }

    /// Returns the permanent fixed GPU base pointer for one named plane inside a merged
    /// `Paged` or `PerSeq` pool (`base_ptr + plane.byte_offset`).
    pub fn plane_base_ptr(&self, plane_name: &str) -> Result<u64, CudaError> {
        match &self.layout {
            VmmStateLayout::Paged { planes, .. } => {
                let plane = planes.get(plane_name).ok_or_else(|| {
                    CudaError::caller_api(
                        format!("states.{plane_name}"),
                        "declared paged plane name",
                        plane_name,
                        "paged plane not found in merged VMM state pool",
                    )
                })?;
                Ok(self.base_ptr + plane.byte_offset)
            }
            VmmStateLayout::PerSeq { planes, .. } => {
                let plane = planes.get(plane_name).ok_or_else(|| {
                    CudaError::caller_api(
                        format!("states.{plane_name}"),
                        "declared per-seq plane name",
                        plane_name,
                        "per-seq plane not found in merged VMM state pool",
                    )
                })?;
                Ok(self.base_ptr + plane.byte_offset)
            }
            _ => Err(CudaError::caller_api(
                format!("states.{}", self.name),
                "StateKind::Paged or StateKind::PerSeq",
                format!("{:?}", self.kind),
                "plane_base_ptr is only valid for Paged or PerSeq state pools",
            )),
        }
    }

    /// Returns `(device_ptr, logical_bytes)` for one named plane within physical frame `page_id`.
    pub fn plane_page_span(
        &self,
        plane_name: &str,
        page_id: u32,
    ) -> Result<(u64, usize), CudaError> {
        match &self.layout {
            VmmStateLayout::Paged {
                frame_size,
                total_pages,
                planes,
                ..
            } => {
                if page_id >= *total_pages {
                    return Err(CudaError::caller_api(
                        format!("states.{plane_name}.page_id"),
                        format!("0..{total_pages}"),
                        page_id.to_string(),
                        "page_id out of bounds for VMM state pool",
                    ));
                }
                let plane = planes.get(plane_name).ok_or_else(|| {
                    CudaError::caller_api(
                        format!("states.{plane_name}"),
                        "declared paged plane name",
                        plane_name,
                        "paged plane not found in merged VMM state pool",
                    )
                })?;
                let len = usize::try_from(plane.logical_bytes).map_err(|_| {
                    CudaError::caller_api(
                        format!("states.{plane_name}"),
                        "logical_bytes fitting in usize",
                        plane.logical_bytes.to_string(),
                        "plane logical byte size exceeds usize",
                    )
                })?;
                let off = (page_id as u64)
                    .saturating_mul(*frame_size as u64)
                    .saturating_add(plane.byte_offset);
                Ok((self.base_ptr + off, len))
            }
            _ => Err(CudaError::caller_api(
                format!("states.{}", self.name),
                "StateKind::Paged",
                format!("{:?}", self.kind),
                "plane_page_span is only valid for Paged state pools",
            )),
        }
    }

    /// Synchronously reads one named plane within physical frame `page_id` into host bytes.
    pub fn read_plane_page_to_host(
        &self,
        plane_name: &str,
        page_id: u32,
    ) -> Result<Vec<u8>, CudaError> {
        let (ptr, len) = self.plane_page_span(plane_name, page_id)?;
        let mut out = vec![0u8; len];
        self.ctx
            .with_util_stream("VmmStatePool::read_plane_page_to_host", |stream| {
                // SAFETY: `[ptr, ptr + len)` is a valid mapped plane inside this VMM pool and `out`
                // stays live until `with_util_stream` synchronizes `stream`.
                let rc = unsafe {
                    (self.ctx.driver().cuMemcpyDtoHAsync)(
                        out.as_mut_ptr() as *mut c_void,
                        ptr,
                        len,
                        stream,
                    )
                };
                self.ctx
                    .driver()
                    .check(rc, "cuMemcpyDtoHAsync(VmmStatePool::plane_page)")
            })?;
        Ok(out)
    }

    /// Synchronously writes `src` at `byte_offset` inside one named plane of physical frame `page_id`.
    pub fn write_plane_page_slice_from_host(
        &self,
        plane_name: &str,
        page_id: u32,
        byte_offset: usize,
        src: &[u8],
    ) -> Result<(), CudaError> {
        let (ptr, len) = self.plane_page_span(plane_name, page_id)?;
        self.write_device_slice_from_host(
            ptr,
            len,
            byte_offset,
            src,
            "VmmStatePool::write_plane_page_slice_from_host",
        )
    }

    /// Returns `(device_ptr, frame_size)` for merged physical frame `slot_id` on a `PerSeq` pool.
    pub fn slot_span(&self, slot_id: u32) -> Result<(u64, usize), CudaError> {
        match self.layout {
            VmmStateLayout::PerSeq {
                frame_size,
                total_slots,
                ..
            } => {
                if slot_id >= total_slots {
                    return Err(CudaError::caller_api(
                        format!("states.{}.slot_id", self.name),
                        format!("0..{total_slots}"),
                        slot_id.to_string(),
                        "slot_id out of bounds for VMM state pool",
                    ));
                }
                let off = (slot_id as u64).saturating_mul(frame_size as u64);
                Ok((self.base_ptr + off, frame_size))
            }
            _ => Err(CudaError::caller_api(
                format!("states.{}", self.name),
                "StateKind::PerSeq",
                format!("{:?}", self.kind),
                "slot_span is only valid for PerSeq state pools",
            )),
        }
    }

    /// Returns `(device_ptr, logical_bytes)` for one named plane within physical slot `slot_id`.
    pub fn plane_slot_span(
        &self,
        plane_name: &str,
        slot_id: u32,
    ) -> Result<(u64, usize), CudaError> {
        match &self.layout {
            VmmStateLayout::PerSeq {
                frame_size,
                total_slots,
                planes,
            } => {
                if slot_id >= *total_slots {
                    return Err(CudaError::caller_api(
                        format!("states.{plane_name}.slot_id"),
                        format!("0..{total_slots}"),
                        slot_id.to_string(),
                        "slot_id out of bounds for VMM state pool",
                    ));
                }
                let plane = planes.get(plane_name).ok_or_else(|| {
                    CudaError::caller_api(
                        format!("states.{plane_name}"),
                        "declared per-seq plane name",
                        plane_name,
                        "per-seq plane not found in merged VMM state pool",
                    )
                })?;
                let len = usize::try_from(plane.logical_bytes).map_err(|_| {
                    CudaError::caller_api(
                        format!("states.{plane_name}"),
                        "logical_bytes fitting in usize",
                        plane.logical_bytes.to_string(),
                        "plane logical byte size exceeds usize",
                    )
                })?;
                let off = (slot_id as u64)
                    .saturating_mul(*frame_size as u64)
                    .saturating_add(plane.byte_offset);
                Ok((self.base_ptr + off, len))
            }
            _ => Err(CudaError::caller_api(
                format!("states.{}", self.name),
                "StateKind::PerSeq",
                format!("{:?}", self.kind),
                "plane_slot_span is only valid for PerSeq state pools",
            )),
        }
    }

    /// Synchronously reads one named plane within physical slot `slot_id` into host bytes.
    pub fn read_plane_slot_to_host(
        &self,
        plane_name: &str,
        slot_id: u32,
    ) -> Result<Vec<u8>, CudaError> {
        let (ptr, len) = self.plane_slot_span(plane_name, slot_id)?;
        let mut out = vec![0u8; len];
        self.ctx
            .with_util_stream("VmmStatePool::read_plane_slot_to_host", |stream| {
                // SAFETY: `[ptr, ptr + len)` is a valid mapped plane inside this VMM pool and `out`
                // stays live until `with_util_stream` synchronizes `stream`.
                let rc = unsafe {
                    (self.ctx.driver().cuMemcpyDtoHAsync)(
                        out.as_mut_ptr() as *mut c_void,
                        ptr,
                        len,
                        stream,
                    )
                };
                self.ctx
                    .driver()
                    .check(rc, "cuMemcpyDtoHAsync(VmmStatePool::plane_slot)")
            })?;
        Ok(out)
    }

    /// Synchronously writes `src` at `byte_offset` inside one named plane of physical slot `slot_id`.
    pub fn write_plane_slot_slice_from_host(
        &self,
        plane_name: &str,
        slot_id: u32,
        byte_offset: usize,
        src: &[u8],
    ) -> Result<(), CudaError> {
        let (ptr, len) = self.plane_slot_span(plane_name, slot_id)?;
        self.write_device_slice_from_host(
            ptr,
            len,
            byte_offset,
            src,
            "VmmStatePool::write_plane_slot_slice_from_host",
        )
    }

    /// Synchronously reads one physical page from GPU memory into host bytes (e.g., for SHA-256 verification).
    pub fn read_page_to_host(&self, page_id: u32) -> Result<Vec<u8>, CudaError> {
        let (ptr, len) = self.page_span(page_id)?;
        let mut out = vec![0u8; len];
        self.ctx
            .with_util_stream("VmmStatePool::read_page_to_host", |stream| {
                // SAFETY: `[ptr, ptr + len)` is a valid mapped page inside this VMM pool and `out`
                // stays live until `with_util_stream` synchronizes `stream`.
                let rc = unsafe {
                    (self.ctx.driver().cuMemcpyDtoHAsync)(
                        out.as_mut_ptr() as *mut c_void,
                        ptr,
                        len,
                        stream,
                    )
                };
                self.ctx
                    .driver()
                    .check(rc, "cuMemcpyDtoHAsync(VmmStatePool::page)")
            })?;
        Ok(out)
    }

    /// Synchronously reads one physical per-sequence slot from GPU memory into host bytes.
    pub fn read_slot_to_host(&self, slot_id: u32) -> Result<Vec<u8>, CudaError> {
        let (ptr, len) = self.slot_span(slot_id)?;
        let mut out = vec![0u8; len];
        self.ctx
            .with_util_stream("VmmStatePool::read_slot_to_host", |stream| {
                // SAFETY: `[ptr, ptr + len)` is a valid mapped slot inside this VMM pool and `out`
                // stays live until `with_util_stream` synchronizes `stream`.
                let rc = unsafe {
                    (self.ctx.driver().cuMemcpyDtoHAsync)(
                        out.as_mut_ptr() as *mut c_void,
                        ptr,
                        len,
                        stream,
                    )
                };
                self.ctx
                    .driver()
                    .check(rc, "cuMemcpyDtoHAsync(VmmStatePool::slot)")
            })?;
        Ok(out)
    }

    /// Synchronously writes `src` at `byte_offset` inside one physical `Paged` state page.
    pub fn write_page_slice_from_host(
        &self,
        page_id: u32,
        byte_offset: usize,
        src: &[u8],
    ) -> Result<(), CudaError> {
        let (ptr, len) = self.page_span(page_id)?;
        self.write_device_slice_from_host(
            ptr,
            len,
            byte_offset,
            src,
            "VmmStatePool::write_page_slice_from_host",
        )
    }

    /// Synchronously writes `src` at `byte_offset` inside one physical `PerSeq` state slot.
    pub fn write_slot_slice_from_host(
        &self,
        slot_id: u32,
        byte_offset: usize,
        src: &[u8],
    ) -> Result<(), CudaError> {
        let (ptr, len) = self.slot_span(slot_id)?;
        self.write_device_slice_from_host(
            ptr,
            len,
            byte_offset,
            src,
            "VmmStatePool::write_slot_slice_from_host",
        )
    }

    /// Synchronously reads the full logical contents of a `Fixed` state pool into host bytes.
    pub fn read_fixed_to_host(&self) -> Result<Vec<u8>, CudaError> {
        match self.layout {
            VmmStateLayout::Fixed { bytes } => {
                let mut out = vec![0u8; bytes];
                self.ctx
                    .with_util_stream("VmmStatePool::read_fixed_to_host", |stream| {
                        // SAFETY: `[self.base_ptr, self.base_ptr + bytes)` is valid mapped VMM
                        // memory and `out` stays live until `with_util_stream` synchronizes.
                        let rc = unsafe {
                            (self.ctx.driver().cuMemcpyDtoHAsync)(
                                out.as_mut_ptr() as *mut c_void,
                                self.base_ptr,
                                bytes,
                                stream,
                            )
                        };
                        self.ctx
                            .driver()
                            .check(rc, "cuMemcpyDtoHAsync(VmmStatePool::fixed)")
                    })?;
                Ok(out)
            }
            _ => Err(CudaError::caller_api(
                format!("states.{}", self.name),
                "StateKind::Fixed",
                format!("{:?}", self.kind),
                "read_fixed_to_host is only valid for Fixed state pools",
            )),
        }
    }

    /// Synchronously writes `src` at `byte_offset` inside a `Fixed` state pool.
    pub fn write_fixed_slice_from_host(
        &self,
        byte_offset: usize,
        src: &[u8],
    ) -> Result<(), CudaError> {
        match self.layout {
            VmmStateLayout::Fixed { bytes } => self.write_device_slice_from_host(
                self.base_ptr,
                bytes,
                byte_offset,
                src,
                "VmmStatePool::write_fixed_slice_from_host",
            ),
            _ => Err(CudaError::caller_api(
                format!("states.{}", self.name),
                "StateKind::Fixed",
                format!("{:?}", self.kind),
                "write_fixed_slice_from_host is only valid for Fixed state pools",
            )),
        }
    }

    fn write_device_slice_from_host(
        &self,
        span_base: u64,
        span_len: usize,
        byte_offset: usize,
        src: &[u8],
        label: &str,
    ) -> Result<(), CudaError> {
        let end = byte_offset.checked_add(src.len()).ok_or_else(|| {
            CudaError::caller_api(label, "in-bounds offset", "overflow", "offset overflow")
        })?;
        if end > span_len {
            return Err(CudaError::caller_api(
                label,
                format!("<= {span_len} bytes"),
                format!("{byte_offset} + {} bytes", src.len()),
                "host-to-device state slice exceeds VMM span capacity",
            ));
        }
        if src.is_empty() {
            return Ok(());
        }
        self.ctx.with_util_stream(label, |stream| {
            // SAFETY: `[span_base + byte_offset, span_base + end)` lies within valid mapped VMM
            // memory owned by `self` and `src` stays live until `with_util_stream` synchronizes.
            let rc = unsafe {
                (self.ctx.driver().cuMemcpyHtoDAsync)(
                    span_base + byte_offset as u64,
                    src.as_ptr() as *const c_void,
                    src.len(),
                    stream,
                )
            };
            self.ctx
                .driver()
                .check(rc, "cuMemcpyHtoDAsync(VmmStatePool)")
        })
    }

    /// Zero-fills one physical page asynchronously on `stream`.
    pub(crate) fn zero_page_async(
        &self,
        page_id: u32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        ensure_same_device(&self.ctx, &stream.ctx, "VmmStatePool::zero_page_async")?;
        let (ptr, len) = self.page_span(page_id)?;
        self.ctx.bind_current()?;
        // SAFETY: `[ptr, ptr + len)` is a valid mapped page and `stream` is live on `self.ctx`.
        let rc = unsafe { (self.ctx.driver().cuMemsetD8Async)(ptr, 0, len, stream.raw()) };
        self.ctx.driver().check(rc, "cuMemsetD8Async(page)")
    }

    /// Zero-fills one physical per-sequence slot asynchronously on `stream`.
    pub(crate) fn zero_slot_async(
        &self,
        slot_id: u32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        ensure_same_device(&self.ctx, &stream.ctx, "VmmStatePool::zero_slot_async")?;
        let (ptr, len) = self.slot_span(slot_id)?;
        self.ctx.bind_current()?;
        // SAFETY: `[ptr, ptr + len)` is a valid mapped slot and `stream` is live on `self.ctx`.
        let rc = unsafe { (self.ctx.driver().cuMemsetD8Async)(ptr, 0, len, stream.raw()) };
        self.ctx.driver().check(rc, "cuMemsetD8Async(slot)")
    }

    /// Enqueues all device-to-device copies and zero-fills from a [`CopyPlan`] applicable to
    /// this state pool onto `stream` without blocking.
    pub(crate) fn enqueue_copy_plan(
        &self,
        plan: &CopyPlan,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        ensure_same_device(&self.ctx, &stream.ctx, "VmmStatePool::enqueue_copy_plan")?;
        self.ctx.bind_current()?;
        let driver = self.ctx.driver();
        match self.layout {
            VmmStateLayout::Paged { .. } => {
                for &(src_page, dst_page) in &plan.page_copies {
                    let (src_ptr, len) = self.page_span(src_page)?;
                    let (dst_ptr, _) = self.page_span(dst_page)?;
                    if src_page == dst_page {
                        continue;
                    }
                    // SAFETY: `src_ptr` and `dst_ptr` are distinct valid mapped pages of `len` bytes inside `self`.
                    let rc =
                        unsafe { (driver.cuMemcpyDtoDAsync)(dst_ptr, src_ptr, len, stream.raw()) };
                    driver.check(rc, "cuMemcpyDtoDAsync(CopyPlan::page_copy)")?;
                }
            }
            VmmStateLayout::PerSeq { .. } => {
                if let Some((src_slot, dst_slot)) = plan.slot_copy {
                    let (src_ptr, len) = self.slot_span(src_slot)?;
                    let (dst_ptr, _) = self.slot_span(dst_slot)?;
                    if src_slot != dst_slot {
                        // SAFETY: `src_ptr` and `dst_ptr` are distinct valid mapped slots of `len` bytes inside `self`.
                        let rc = unsafe {
                            (driver.cuMemcpyDtoDAsync)(dst_ptr, src_ptr, len, stream.raw())
                        };
                        driver.check(rc, "cuMemcpyDtoDAsync(CopyPlan::slot_copy)")?;
                    }
                }
                for &slot_id in &plan.zero_slots {
                    self.zero_slot_async(slot_id, stream)?;
                }
            }
            VmmStateLayout::Fixed { .. } => {}
        }
        Ok(())
    }
}

/// Tears down a VMM allocation in exact reverse order (optional unmap -> release -> free VA).
fn release_vmm_allocation(
    driver: &crate::sys::CudaDriver,
    base_ptr: CUdeviceptr,
    reserved_bytes: usize,
    phys_handle: CUmemGenericAllocationHandle,
    mapped: bool,
) {
    if mapped {
        // SAFETY: `[base_ptr, base_ptr + reserved_bytes)` was mapped by `cuMemMap` on the active context.
        let _ = unsafe { (driver.cuMemUnmap)(base_ptr, reserved_bytes) };
    }
    // SAFETY: `phys_handle` was created by `cuMemCreate` and is released once.
    let _ = unsafe { (driver.cuMemRelease)(phys_handle) };
    // SAFETY: `[base_ptr, base_ptr + reserved_bytes)` was reserved by `cuMemAddressReserve` and is now unmapped.
    let _ = unsafe { (driver.cuMemAddressFree)(base_ptr, reserved_bytes) };
}

impl Drop for VmmStatePool {
    fn drop(&mut self) {
        let _lifecycle = self.ctx.lock_context_lifecycle();
        if self.ctx.bind_current().is_ok() {
            release_vmm_allocation(
                self.ctx.driver(),
                self.base_ptr,
                self.reserved_bytes,
                self.phys_handle,
                true,
            );
        }
    }
}

// ============================================================================
// NUMA-Bound Pinned Host Staging Buffer
// ============================================================================

enum PinnedBacking {
    /// Anonymous page-aligned `mmap` bound to the GPU's NUMA node before fault-in and registered
    /// with `cuMemHostRegister_v2`.
    RegisteredMmap { map_len: usize },
    /// Standard CUDA driver pinned host allocation (`cuMemHostAlloc` / `cuMemFreeHost`).
    CudaHostAlloc,
}

/// Page-locked host staging buffer bound best-effort to the GPU's local NUMA node and guaranteed
/// fully zero-initialized before any byte slice view is exposed.
pub(crate) struct PinnedHostBuffer {
    ctx: Arc<CudaContext>,
    ptr: *mut u8,
    size_bytes: usize,
    backing: PinnedBacking,
}

// SAFETY: Pinned host memory allocated with `CU_MEMHOSTALLOC_PORTABLE` or registered with
// `CU_MEMHOSTREGISTER_PORTABLE` can be transferred across threads.
unsafe impl Send for PinnedHostBuffer {}

impl PinnedHostBuffer {
    /// Allocates `size_bytes` (`>= 1`) of zero-initialized page-locked host memory.
    ///
    /// When the GPU's Linux NUMA node is known and `cuMemHostRegister_v2` is exported, this
    /// reserves anonymous page-aligned memory via `mmap`, applies `mbind` **before** faulting in
    /// the physical pages, touches/zeros every page on the target node, and then pins the mapping
    /// with `cuMemHostRegister_v2`. If registration is unavailable, it falls back cleanly to
    /// `cuMemHostAlloc` followed by explicit zero-initialization.
    pub(crate) fn alloc(ctx: Arc<CudaContext>, size_bytes: usize) -> Result<Self, CudaError> {
        if size_bytes == 0 {
            return Err(CudaError::caller_api(
                "PinnedHostBuffer::alloc",
                "size_bytes >= 1",
                "0",
                "pinned host buffer size must be positive",
            ));
        }
        ctx.bind_current()?;

        if let (Some(node), Some(reg_fn), Some(_unreg_fn)) = (
            ctx.numa_node(),
            ctx.driver().cuMemHostRegister,
            ctx.driver().cuMemHostUnregister,
        ) && let Some(buf) = try_alloc_numa_registered_mmap(&ctx, reg_fn, size_bytes, node)
        {
            return Ok(buf);
        }

        let mut raw: *mut c_void = std::ptr::null_mut();
        {
            let _lifecycle = ctx.lock_context_lifecycle();
            ctx.bind_current()?;
            // SAFETY: `raw` is a valid stack out-pointer and `size_bytes >= 1`.
            let rc = unsafe {
                (ctx.driver().cuMemHostAlloc)(&mut raw, size_bytes, CU_MEMHOSTALLOC_PORTABLE)
            };
            ctx.driver()
                .check(rc, &format!("cuMemHostAlloc({size_bytes})"))?;
        }
        if raw.is_null() {
            return Err(CudaError::cuda_driver(
                "cuMemHostAlloc",
                "non-null pinned pointer",
                "NULL",
                "cuMemHostAlloc returned null pointer",
            ));
        }
        // SAFETY: `raw` points to `size_bytes` exclusively owned writable host bytes returned by
        // `cuMemHostAlloc`; zero-initializing here ensures `as_mut_slice` never exposes uninit bytes.
        unsafe {
            std::ptr::write_bytes(raw as *mut u8, 0, size_bytes);
        }
        Ok(Self {
            ctx,
            ptr: raw as *mut u8,
            size_bytes,
            backing: PinnedBacking::CudaHostAlloc,
        })
    }

    /// Raw host pointer.
    pub(crate) fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    /// Mutable byte slice view over the full initialized pinned buffer.
    pub(crate) fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `self.ptr` points to `self.size_bytes` exclusively owned, zero-initialized
        // pinned host bytes for the lifetime of `&mut self`.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.size_bytes) }
    }

    /// Capacity in bytes.
    pub(crate) fn size_bytes(&self) -> usize {
        self.size_bytes
    }
}

impl Drop for PinnedHostBuffer {
    fn drop(&mut self) {
        match self.backing {
            PinnedBacking::RegisteredMmap { map_len } => {
                {
                    let _lifecycle = self.ctx.lock_context_lifecycle();
                    if self.ctx.bind_current().is_ok()
                        && let Some(unreg_fn) = self.ctx.driver().cuMemHostUnregister
                    {
                        // SAFETY: `self.ptr` was registered with `cuMemHostRegister_v2` and is
                        // unregistered exactly once here before unmapping.
                        unsafe {
                            let _ = unreg_fn(self.ptr as *mut c_void);
                        }
                    }
                }
                // SAFETY: `self.ptr` was returned by `libc::mmap` with length `map_len`.
                unsafe {
                    let _ = libc::munmap(self.ptr as *mut c_void, map_len);
                }
            }
            PinnedBacking::CudaHostAlloc => {
                let _lifecycle = self.ctx.lock_context_lifecycle();
                if self.ctx.bind_current().is_ok() {
                    // SAFETY: `self.ptr` was allocated by `cuMemHostAlloc` and is freed once here.
                    unsafe {
                        let _ = (self.ctx.driver().cuMemFreeHost)(self.ptr as *mut c_void);
                    }
                }
            }
        }
    }
}

fn try_alloc_numa_registered_mmap(
    ctx: &Arc<CudaContext>,
    reg_fn: unsafe extern "C" fn(*mut c_void, usize, libc::c_uint) -> crate::sys::CUresult,
    size_bytes: usize,
    numa_node: i32,
) -> Option<PinnedHostBuffer> {
    // SAFETY: `sysconf(_SC_PAGESIZE)` is a thread-safe POSIX query taking no pointers.
    let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    let page_size = usize::try_from(page_size).ok().filter(|&p| p > 0)?;
    let map_len = size_bytes.checked_next_multiple_of(page_size)?;

    // SAFETY: Anonymous private read-write mapping of `map_len` bytes, page-aligned.
    let raw = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            map_len,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
            -1,
            0,
        )
    };
    if raw == libc::MAP_FAILED || raw.is_null() {
        return None;
    }

    // Bind NUMA policy BEFORE faulting pages in so the kernel allocates physical frames on `numa_node`.
    bind_memory_numa_best_effort(raw, map_len, numa_node);

    // Fault and zero-initialize every page on the bound NUMA node prior to DMA pinning.
    // SAFETY: `[raw, raw + map_len)` is an exclusively owned writable `mmap` region.
    unsafe {
        std::ptr::write_bytes(raw as *mut u8, 0, map_len);
    }

    let rc = {
        let _lifecycle = ctx.lock_context_lifecycle();
        let _ = ctx.bind_current();
        // SAFETY: `[raw, raw + map_len)` is page-aligned, faulted-in writable host memory on active `ctx`.
        unsafe { reg_fn(raw, map_len, CU_MEMHOSTREGISTER_PORTABLE) }
    };
    if rc != crate::sys::CUDA_SUCCESS {
        // SAFETY: Registration failed; release the anonymous mapping cleanly.
        unsafe {
            let _ = libc::munmap(raw, map_len);
        }
        return None;
    }

    Some(PinnedHostBuffer {
        ctx: Arc::clone(ctx),
        ptr: raw as *mut u8,
        size_bytes,
        backing: PinnedBacking::RegisteredMmap { map_len },
    })
}

fn bind_memory_numa_best_effort(ptr: *mut c_void, len: usize, numa_node: i32) {
    if !(0..64).contains(&numa_node) {
        return;
    }
    let nodemask: libc::c_ulong = 1u64.wrapping_shl(numa_node as u32) as libc::c_ulong;
    // Linux `mbind` interprets `maxnode` as `highest_node_id + 1` (reading `maxnode - 1` bits),
    // so `65` covers all 64 bits of a single 64-bit `c_ulong` mask (`0..64`).
    let maxnode: libc::c_ulong = 65;
    // SAFETY: Linux `SYS_mbind` syscall accepts a page-aligned host address, page-aligned length,
    // policy, pointer to a valid 64-bit `c_ulong` bitmask covering `maxnode - 1 == 64` bits, and
    // flags = 0 (best-effort; EPERM in restricted containers is intentionally ignored).
    unsafe {
        let _ = libc::syscall(
            libc::SYS_mbind,
            ptr,
            len,
            MPOL_PREFERRED,
            &nodemask as *const libc::c_ulong,
            maxnode,
            0 as libc::c_uint,
        );
    }
}

#[cfg(test)]
mod gpu_tests {
    use super::*;

    #[test]
    fn pinned_host_buffer_zero_init() {
        let ctx = CudaContext::new(0).expect("GPU 0 must be available for makos-cuda gpu_tests");
        let mut pinned = PinnedHostBuffer::alloc(ctx, 8192).expect("alloc pinned host buffer");
        assert!(
            pinned.as_mut_slice().iter().all(|&b| b == 0),
            "PinnedHostBuffer must be zero-initialized before exposing &mut [u8]"
        );
    }
}
