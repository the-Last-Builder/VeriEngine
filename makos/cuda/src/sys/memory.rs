//! Pure CUDA RAII memory primitives: `DeviceBuffer`, permanent fixed-address `VmmRegion`,
//! and NUMA-bound `PinnedHostBuffer`.
//!
//! Together with `sys/dlopen.rs`, this file is the sole location in the workspace permitted to
//! call raw CUDA memory allocation, VMM mapping, or host-pinning symbols.

use std::ffi::c_void;
use std::sync::Arc;

use super::context::CudaContext;
use super::dlopen::{
    CU_MEM_ACCESS_FLAGS_PROT_READWRITE, CU_MEM_ALLOC_GRANULARITY_MINIMUM,
    CU_MEM_LOCATION_TYPE_DEVICE, CU_MEMHOSTALLOC_PORTABLE, CU_MEMHOSTREGISTER_PORTABLE,
    CUDA_SUCCESS, CUdeviceptr, CUmemAccessDesc, CUmemAllocationProp, CUmemGenericAllocationHandle,
    CUmemLocation, CUresult, CudaDriver,
};
use super::stream::CudaStream;
use crate::error::CudaError;

// Linux `mbind` constant for best-effort local-NUMA pinned staging binding.
const MPOL_PREFERRED: libc::c_int = 1;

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
        let buf = Self {
            ctx,
            ptr,
            size_bytes,
        };
        buf.ctx
            .with_util_stream("DeviceBuffer::alloc_zeroed", |stream| {
                // SAFETY: `buf.ptr` is a freshly allocated valid device range of `size_bytes`
                // bytes and `stream` is this context's live non-blocking utility stream.
                let rc =
                    unsafe { (buf.ctx.driver().cuMemsetD8Async)(buf.ptr, 0, size_bytes, stream) };
                buf.ctx
                    .driver()
                    .check(rc, "cuMemsetD8Async(DeviceBuffer::alloc_zeroed)")
            })?;
        Ok(buf)
    }

    /// Permanent GPU device virtual address of this allocation.
    pub fn device_ptr(&self) -> u64 {
        self.ptr
    }

    /// Allocated capacity in bytes.
    pub fn size_bytes(&self) -> usize {
        self.size_bytes
    }

    fn check_bounds(&self, byte_offset: usize, len: usize, label: &str) -> Result<(), CudaError> {
        let end = byte_offset.checked_add(len).ok_or_else(|| {
            CudaError::caller_api(label, "in-bounds offset", "overflow", "offset overflow")
        })?;
        if end > self.size_bytes {
            return Err(CudaError::caller_api(
                label,
                format!("<= {} bytes", self.size_bytes),
                format!("{byte_offset} + {len} bytes"),
                "copy exceeds device buffer capacity",
            ));
        }
        Ok(())
    }

    /// Synchronously uploads `src` bytes into `[byte_offset..byte_offset + src.len())`.
    pub(crate) fn copy_from_host(&self, byte_offset: usize, src: &[u8]) -> Result<(), CudaError> {
        self.check_bounds(byte_offset, src.len(), "DeviceBuffer::copy_from_host")?;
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
        self.check_bounds(byte_offset, dst.len(), "DeviceBuffer::copy_to_host")?;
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
    /// and synchronizes `stream` before returning.
    pub(crate) fn copy_from_host_on_stream(
        &self,
        byte_offset: usize,
        src: &[u8],
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        self.check_bounds(
            byte_offset,
            src.len(),
            "DeviceBuffer::copy_from_host_on_stream",
        )?;
        if src.is_empty() {
            return Ok(());
        }
        self.ctx
            .ensure_same_device(stream.context(), "DeviceBuffer::copy_from_host_on_stream")?;
        self.ctx.bind_current()?;
        // SAFETY: `self.ptr + byte_offset` is within bounds, `src` remains valid until
        // `stream.synchronize()` completes below, and `stream` is live.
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
        self.check_bounds(
            byte_offset,
            dst.len(),
            "DeviceBuffer::copy_to_host_on_stream",
        )?;
        if dst.is_empty() {
            return Ok(());
        }
        self.ctx
            .ensure_same_device(stream.context(), "DeviceBuffer::copy_to_host_on_stream")?;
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

    /// Enqueues an asynchronous pinned-host-to-device copy into `[dst_offset..dst_offset + len)`.
    pub(crate) fn copy_from_pinned_async(
        &self,
        dst_offset: usize,
        src_pinned: &PinnedHostBuffer,
        src_offset: usize,
        len: usize,
        stream: &CudaStream,
        label: &str,
    ) -> Result<(), CudaError> {
        self.check_bounds(dst_offset, len, label)?;
        self.ctx.ensure_same_device(stream.context(), label)?;
        stream.copy_pinned_to_dev_ptr_async(
            self.ptr + dst_offset as u64,
            src_pinned,
            src_offset,
            len,
            label,
        )
    }

    /// Enqueues an asynchronous device-to-device copy from `src[src_offset..src_offset + len)`
    /// into `self[dst_offset..dst_offset + len)`.
    pub(crate) fn copy_from_device_async(
        &self,
        dst_offset: usize,
        src: &Self,
        src_offset: usize,
        len: usize,
        stream: &CudaStream,
        label: &str,
    ) -> Result<(), CudaError> {
        self.check_bounds(dst_offset, len, label)?;
        src.check_bounds(src_offset, len, label)?;
        self.ctx.ensure_same_device(&src.ctx, label)?;
        self.ctx.ensure_same_device(stream.context(), label)?;
        if len == 0 {
            return Ok(());
        }
        self.ctx.bind_current()?;
        // SAFETY: Both device ranges were bounds-checked against `self` and `src` above, and
        // `stream` is a live stream on the same `CudaContext`.
        let rc = unsafe {
            (self.ctx.driver().cuMemcpyDtoDAsync)(
                self.ptr + dst_offset as u64,
                src.ptr + src_offset as u64,
                len,
                stream.raw(),
            )
        };
        self.ctx.driver().check(rc, label)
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
        self.ctx
            .ensure_same_device(stream.context(), "DeviceBuffer::fill_byte_on_stream")?;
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
// Permanent Fixed-Address CUDA VMM Region
// ============================================================================

/// Permanent fixed-address CUDA VMM memory mapping (`cuMemAddressReserve` + `cuMemCreate` +
/// `cuMemMap` + `cuMemSetAccess`), established once at load time and never remapped at runtime.
pub(crate) struct VmmRegion {
    ctx: Arc<CudaContext>,
    base_ptr: CUdeviceptr,
    reserved_bytes: usize,
    logical_bytes: usize,
    phys_handle: CUmemGenericAllocationHandle,
}

// SAFETY: Permanent VMM device pointer and handle are valid across threads bound to `ctx`.
unsafe impl Send for VmmRegion {}
// SAFETY: Shared references only read immutable metadata or issue bounds-checked driver copies.
unsafe impl Sync for VmmRegion {}

impl VmmRegion {
    /// Allocates and zero-initializes a permanent fixed-address VMM region of at least
    /// `logical_bytes` bytes (rounded up to device VMM allocation granularity).
    pub(crate) fn allocate_zeroed(
        ctx: Arc<CudaContext>,
        name: &str,
        logical_bytes: usize,
    ) -> Result<Self, CudaError> {
        if !ctx.vmm_supported() {
            return Err(CudaError::cuda_driver(
                format!("VmmRegion({name})"),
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
                    "cuMemGetAllocationGranularity",
                    "non-zero allocation granularity",
                    "0",
                    "CUDA driver returned zero VMM allocation granularity",
                ));
            }
            let reserved_bytes = logical_bytes
                .max(1)
                .checked_next_multiple_of(granularity)
                .ok_or_else(|| {
                    CudaError::caller_api(
                        format!("states.{name}"),
                        "VMM reserved size fitting in usize",
                        "overflow",
                        "VMM granularity-aligned reservation overflow",
                    )
                })?;

            let mut base_ptr: CUdeviceptr = 0;
            // SAFETY: `base_ptr` is a valid out-pointer; `reserved_bytes` is granularity-aligned.
            let rc =
                unsafe { (driver.cuMemAddressReserve)(&mut base_ptr, reserved_bytes, 0, 0, 0) };
            driver.check(
                rc,
                &format!("cuMemAddressReserve(states.{name}, {reserved_bytes} bytes)"),
            )?;

            let mut phys_handle: CUmemGenericAllocationHandle = 0;
            // SAFETY: `phys_handle` and `prop` are valid stack values; `reserved_bytes` is granularity-aligned.
            let rc = unsafe { (driver.cuMemCreate)(&mut phys_handle, reserved_bytes, &prop, 0) };
            if let Err(err) = driver.check(
                rc,
                &format!("cuMemCreate(states.{name}, {reserved_bytes} bytes)"),
            ) {
                // SAFETY: `base_ptr` was reserved above and is not mapped yet.
                let _ = unsafe { (driver.cuMemAddressFree)(base_ptr, reserved_bytes) };
                return Err(err);
            }

            // SAFETY: `base_ptr` and `phys_handle` are valid, matching `reserved_bytes`.
            let rc = unsafe { (driver.cuMemMap)(base_ptr, reserved_bytes, 0, phys_handle, 0) };
            if let Err(err) = driver.check(rc, &format!("cuMemMap(states.{name})")) {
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
            // SAFETY: `[base_ptr, base_ptr + reserved_bytes)` is mapped and `access` is a valid descriptor.
            let rc = unsafe { (driver.cuMemSetAccess)(base_ptr, reserved_bytes, &access, 1) };
            if let Err(err) = driver.check(rc, &format!("cuMemSetAccess(states.{name})")) {
                release_vmm_allocation(driver, base_ptr, reserved_bytes, phys_handle, true);
                return Err(err);
            }
            (base_ptr, reserved_bytes, phys_handle)
        };

        let region = Self {
            ctx,
            base_ptr,
            reserved_bytes,
            logical_bytes,
            phys_handle,
        };

        region
            .ctx
            .with_util_stream("VmmRegion::allocate_zeroed", |stream| {
                // SAFETY: `[base_ptr, base_ptr + reserved_bytes)` is mapped read-write on this
                // context and `stream` is this context's live non-blocking utility stream.
                let rc = unsafe {
                    (region.ctx.driver().cuMemsetD8Async)(base_ptr, 0, reserved_bytes, stream)
                };
                region
                    .ctx
                    .driver()
                    .check(rc, &format!("cuMemsetD8Async(states.{name})"))
            })?;

        Ok(region)
    }

    pub(crate) fn base_ptr(&self) -> u64 {
        self.base_ptr
    }

    pub(crate) fn reserved_bytes(&self) -> usize {
        self.reserved_bytes
    }

    pub(crate) fn logical_bytes(&self) -> usize {
        self.logical_bytes
    }

    fn check_range(&self, byte_offset: usize, len: usize, label: &str) -> Result<(), CudaError> {
        let end = byte_offset.checked_add(len).ok_or_else(|| {
            CudaError::caller_api(label, "in-bounds offset", "overflow", "offset overflow")
        })?;
        if end > self.logical_bytes {
            return Err(CudaError::caller_api(
                label,
                format!("<= {} bytes", self.logical_bytes),
                format!("{byte_offset} + {len} bytes"),
                "range exceeds VMM region capacity",
            ));
        }
        Ok(())
    }

    /// Synchronously reads `[byte_offset..byte_offset + dst.len())` into `dst`.
    pub(crate) fn read_to_host(
        &self,
        byte_offset: usize,
        dst: &mut [u8],
        label: &str,
    ) -> Result<(), CudaError> {
        self.check_range(byte_offset, dst.len(), label)?;
        if dst.is_empty() {
            return Ok(());
        }
        self.ctx.with_util_stream(label, |stream| {
            // SAFETY: `[self.base_ptr + byte_offset, +dst.len())` was bounds-checked against
            // `self.logical_bytes` and `dst` stays live until `with_util_stream` synchronizes.
            let rc = unsafe {
                (self.ctx.driver().cuMemcpyDtoHAsync)(
                    dst.as_mut_ptr() as *mut c_void,
                    self.base_ptr + byte_offset as u64,
                    dst.len(),
                    stream,
                )
            };
            self.ctx.driver().check(rc, label)
        })
    }

    /// Synchronously writes `src` into `[byte_offset..byte_offset + src.len())`.
    pub(crate) fn write_from_host(
        &self,
        byte_offset: usize,
        src: &[u8],
        label: &str,
    ) -> Result<(), CudaError> {
        self.check_range(byte_offset, src.len(), label)?;
        if src.is_empty() {
            return Ok(());
        }
        self.ctx.with_util_stream(label, |stream| {
            // SAFETY: `[self.base_ptr + byte_offset, +src.len())` was bounds-checked against
            // `self.logical_bytes` and `src` stays live until `with_util_stream` synchronizes.
            let rc = unsafe {
                (self.ctx.driver().cuMemcpyHtoDAsync)(
                    self.base_ptr + byte_offset as u64,
                    src.as_ptr() as *const c_void,
                    src.len(),
                    stream,
                )
            };
            self.ctx.driver().check(rc, label)
        })
    }

    /// Zero-fills `[byte_offset..byte_offset + len)` asynchronously on `stream`.
    pub(crate) fn zero_range_async(
        &self,
        byte_offset: usize,
        len: usize,
        stream: &CudaStream,
        label: &str,
    ) -> Result<(), CudaError> {
        self.check_range(byte_offset, len, label)?;
        self.ctx.ensure_same_device(stream.context(), label)?;
        if len == 0 {
            return Ok(());
        }
        self.ctx.bind_current()?;
        // SAFETY: `[self.base_ptr + byte_offset, +len)` is within mapped VMM memory owned by `self`.
        let rc = unsafe {
            (self.ctx.driver().cuMemsetD8Async)(
                self.base_ptr + byte_offset as u64,
                0,
                len,
                stream.raw(),
            )
        };
        self.ctx.driver().check(rc, label)
    }

    /// Copies `[src_offset..src_offset + len)` to `[dst_offset..dst_offset + len)` within this
    /// VMM region asynchronously on `stream`.
    pub(crate) fn copy_internal_async(
        &self,
        dst_offset: usize,
        src_offset: usize,
        len: usize,
        stream: &CudaStream,
        label: &str,
    ) -> Result<(), CudaError> {
        self.check_range(dst_offset, len, label)?;
        self.check_range(src_offset, len, label)?;
        self.ctx.ensure_same_device(stream.context(), label)?;
        if len == 0 || dst_offset == src_offset {
            return Ok(());
        }
        self.ctx.bind_current()?;
        // SAFETY: Both ranges are bounds-checked inside `self` and `stream` is live on `self.ctx`.
        let rc = unsafe {
            (self.ctx.driver().cuMemcpyDtoDAsync)(
                self.base_ptr + dst_offset as u64,
                self.base_ptr + src_offset as u64,
                len,
                stream.raw(),
            )
        };
        self.ctx.driver().check(rc, label)
    }
}

/// Tears down a VMM allocation in exact reverse order (optional unmap -> release -> free VA).
fn release_vmm_allocation(
    driver: &CudaDriver,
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

impl Drop for VmmRegion {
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
    RegisteredMmap { map_len: usize },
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

    pub(super) fn context(&self) -> &Arc<CudaContext> {
        &self.ctx
    }

    pub(super) fn as_ptr(&self) -> *const u8 {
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
    reg_fn: unsafe extern "C" fn(*mut c_void, usize, libc::c_uint) -> CUresult,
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

    bind_memory_numa_best_effort(raw, map_len, numa_node);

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
    if rc != CUDA_SUCCESS {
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
    let Ok(bit) = u32::try_from(numa_node) else {
        return;
    };
    if bit >= 64 {
        return;
    }
    let nodemask: libc::c_ulong = (1u64 << bit) as libc::c_ulong;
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
