//! Non-blocking CUDA streams, lightweight events, and stream-ordered async transfer primitives.

use std::ffi::c_void;
use std::sync::Arc;

use super::context::CudaContext;
use super::dlopen::{CU_EVENT_DISABLE_TIMING, CU_STREAM_NON_BLOCKING, CUevent, CUstream};
use super::memory::PinnedHostBuffer;
use crate::error::CudaError;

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

    pub(super) fn context(&self) -> &Arc<CudaContext> {
        &self.ctx
    }

    pub(super) fn raw(&self) -> CUstream {
        self.raw
    }

    /// Raw `CUstream` address cast to `usize` for `VeriCache` `ExternalStream` registration.
    pub(crate) fn raw_addr(&self) -> usize {
        self.raw as usize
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
        self.ctx
            .ensure_same_device(&event.ctx, "CudaStream::wait_event")?;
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

    /// Enqueues an asynchronous pinned-host-to-device copy into a caller-validated device address
    /// `dst_dev_ptr` (`[src_offset..src_offset + len)` inside `src_pinned`).
    pub(crate) fn copy_pinned_to_dev_ptr_async(
        &self,
        dst_dev_ptr: u64,
        src_pinned: &PinnedHostBuffer,
        src_offset: usize,
        len: usize,
        label: &str,
    ) -> Result<(), CudaError> {
        self.ctx.ensure_same_device(src_pinned.context(), label)?;
        let end = src_offset.checked_add(len).ok_or_else(|| {
            CudaError::caller_api(
                label,
                "in-bounds pinned offset",
                "overflow",
                "offset overflow",
            )
        })?;
        if end > src_pinned.size_bytes() {
            return Err(CudaError::caller_api(
                label,
                format!("<= {} bytes", src_pinned.size_bytes()),
                format!("{src_offset} + {len} bytes"),
                "pinned host copy exceeds staging buffer capacity",
            ));
        }
        if len == 0 {
            return Ok(());
        }
        self.ctx.bind_current()?;
        // SAFETY: `[src_offset..src_offset + len)` was bounds-checked above against `src_pinned`.
        let src_ptr = unsafe { src_pinned.as_ptr().add(src_offset) };
        // SAFETY: `src_ptr` points to `len` pinned initialized host bytes, `dst_dev_ptr` is a
        // caller-validated device range of at least `len` bytes, and `self.raw` is a live stream.
        let rc = unsafe {
            (self.ctx.driver().cuMemcpyHtoDAsync)(
                dst_dev_ptr,
                src_ptr as *const c_void,
                len,
                self.raw,
            )
        };
        self.ctx.driver().check(rc, label)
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
        self.ctx
            .ensure_same_device(&stream.ctx, "CudaEvent::record")?;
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
