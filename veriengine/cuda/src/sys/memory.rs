//! Pure CUDA RAII memory primitives: `DeviceBuffer`, permanent fixed-address `VmmRegion`,
//! and NUMA-bound `PinnedHostBuffer`.
//!
//! Together with `sys/dlopen.rs`, this file is the sole location in the workspace permitted to
//! call raw CUDA memory allocation, VMM mapping, or host-pinning symbols.

use std::ffi::{c_int, c_void};
use std::os::fd::{AsFd, AsRawFd, BorrowedFd, FromRawFd, OwnedFd, RawFd};
use std::sync::Arc;

use super::context::CudaContext;
use super::dlopen::{
    CU_MEM_ACCESS_FLAGS_PROT_READWRITE, CU_MEM_ALLOC_GRANULARITY_MINIMUM,
    CU_MEM_ALLOC_GRANULARITY_RECOMMENDED, CU_MEM_HANDLE_TYPE_NONE,
    CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, CU_MEM_LOCATION_TYPE_DEVICE,
    CU_MEMHOSTALLOC_DEVICEMAP, CU_MEMHOSTALLOC_PORTABLE, CU_MEMHOSTREGISTER_DEVICEMAP,
    CU_MEMHOSTREGISTER_PORTABLE, CU_MULTICAST_GRANULARITY_MINIMUM,
    CU_MULTICAST_GRANULARITY_RECOMMENDED, CUDA_SUCCESS, CUdeviceptr, CUmemAccessDesc,
    CUmemAllocationProp, CUmemGenericAllocationHandle, CUmemLocation, CUmulticastObjectProp,
    CUresult, CudaDriver,
};
use super::ipc::UnixGroupBootstrap;
use super::stream::CudaStream;
use crate::error::CudaError;

/// Minimum alignment (2 MiB) used for exported VMM allocations so cross-process peer and NVLS
/// multicast bindings always satisfy granularity requirements across GPUs.
const EXPORTED_VMM_MIN_GRANULARITY: usize = 2 * 1024 * 1024;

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
        Self::allocate_internal(ctx, name, logical_bytes, false, 1)
    }

    /// Allocates and zero-initializes a permanent fixed-address VMM region marked exportable via
    /// `CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR` with alignment >= `max(2 MiB, min_granularity)`.
    pub(crate) fn allocate_exportable_zeroed(
        ctx: Arc<CudaContext>,
        name: &str,
        logical_bytes: usize,
        min_granularity: usize,
    ) -> Result<Self, CudaError> {
        Self::allocate_internal(
            ctx,
            name,
            logical_bytes,
            true,
            min_granularity.max(EXPORTED_VMM_MIN_GRANULARITY),
        )
    }

    pub(crate) fn state_granularity(ctx: &CudaContext) -> Result<usize, CudaError> {
        let _lifecycle = ctx.lock_context_lifecycle();
        ctx.bind_current()?;
        Self::allocation_properties(ctx, false).map(|(_, granularity)| granularity)
    }

    fn allocation_properties(
        ctx: &CudaContext,
        export_posix_fd: bool,
    ) -> Result<(CUmemAllocationProp, usize), CudaError> {
        let driver = ctx.driver();
        let handle_types = if export_posix_fd {
            CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR
        } else {
            CU_MEM_HANDLE_TYPE_NONE
        };
        let prop = CUmemAllocationProp::pinned_device_vmm_with_handle_types(
            ctx.device_ordinal(),
            ctx.gdr_vmm_supported(),
            handle_types,
        );
        let gran_opt = if export_posix_fd {
            CU_MEM_ALLOC_GRANULARITY_RECOMMENDED
        } else {
            CU_MEM_ALLOC_GRANULARITY_MINIMUM
        };
        let mut granularity: usize = 0;
        // SAFETY: `granularity` and `prop` are valid stack values for `cuMemGetAllocationGranularity`.
        let rc =
            unsafe { (driver.cuMemGetAllocationGranularity)(&mut granularity, &prop, gran_opt) };
        driver.check(rc, "cuMemGetAllocationGranularity")?;
        if granularity == 0 {
            return Err(CudaError::cuda_driver(
                "cuMemGetAllocationGranularity",
                "non-zero allocation granularity",
                "0",
                "CUDA driver returned zero VMM allocation granularity",
            ));
        }
        Ok((prop, granularity))
    }

    fn allocate_internal(
        ctx: Arc<CudaContext>,
        name: &str,
        logical_bytes: usize,
        export_posix_fd: bool,
        min_granularity: usize,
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
            let (prop, granularity) = Self::allocation_properties(&ctx, export_posix_fd)?;
            let effective_gran =
                lcm_granularity(granularity, min_granularity.max(1)).ok_or_else(|| {
                    CudaError::caller_api(
                        format!("buffers.{name}"),
                        "VMM granularity fitting in usize",
                        "overflow",
                        "VMM alignment granularity overflow",
                    )
                })?;
            let reserved_bytes = logical_bytes
                .max(1)
                .checked_next_multiple_of(effective_gran)
                .ok_or_else(|| {
                    CudaError::caller_api(
                        format!("buffers.{name}"),
                        "VMM reserved size fitting in usize",
                        "overflow",
                        "VMM granularity-aligned reservation overflow",
                    )
                })?;

            let mut base_ptr: CUdeviceptr = 0;
            // SAFETY: `base_ptr` is a valid out-pointer; `reserved_bytes` is granularity-aligned.
            let rc = unsafe {
                (driver.cuMemAddressReserve)(&mut base_ptr, reserved_bytes, effective_gran, 0, 0)
            };
            driver.check(
                rc,
                &format!("cuMemAddressReserve({name}, {reserved_bytes} bytes)"),
            )?;

            let mut phys_handle: CUmemGenericAllocationHandle = 0;
            // SAFETY: `phys_handle` and `prop` are valid stack values; `reserved_bytes` is granularity-aligned.
            let rc = unsafe { (driver.cuMemCreate)(&mut phys_handle, reserved_bytes, &prop, 0) };
            if let Err(err) =
                driver.check(rc, &format!("cuMemCreate({name}, {reserved_bytes} bytes)"))
            {
                // SAFETY: `base_ptr` was reserved above and is not mapped yet.
                let _ = unsafe { (driver.cuMemAddressFree)(base_ptr, reserved_bytes) };
                return Err(err);
            }

            // SAFETY: `base_ptr` and `phys_handle` are valid, matching `reserved_bytes`.
            let rc = unsafe { (driver.cuMemMap)(base_ptr, reserved_bytes, 0, phys_handle, 0) };
            if let Err(err) = driver.check(rc, &format!("cuMemMap({name})")) {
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
            if let Err(err) = driver.check(rc, &format!("cuMemSetAccess({name})")) {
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
                    .check(rc, &format!("cuMemsetD8Async({name})"))
            })?;

        Ok(region)
    }

    pub(crate) fn phys_handle(&self) -> CUmemGenericAllocationHandle {
        self.phys_handle
    }

    /// Exports this VMM physical handle as a shareable POSIX file descriptor (`OwnedFd`).
    pub(crate) fn export_posix_fd(&self, name: &str) -> Result<OwnedFd, CudaError> {
        let driver = self.ctx.driver();
        let export_fn = driver.cuMemExportToShareableHandle.ok_or_else(|| {
            CudaError::cuda_driver(
                format!("cuMemExportToShareableHandle({name})"),
                "CUDA driver exporting cuMemExportToShareableHandle",
                "unavailable",
                "POSIX FD VMM export is unsupported by loaded CUDA driver",
            )
        })?;
        let _lifecycle = self.ctx.lock_context_lifecycle();
        self.ctx.bind_current()?;
        let mut raw_fd: c_int = -1;
        // SAFETY: `raw_fd` is a valid aligned `c_int` out-parameter for POSIX FD export.
        let rc = unsafe {
            export_fn(
                (&mut raw_fd as *mut c_int).cast::<c_void>(),
                self.phys_handle,
                CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR,
                0,
            )
        };
        driver.check(rc, &format!("cuMemExportToShareableHandle({name})"))?;
        if raw_fd < 0 {
            return Err(CudaError::cuda_driver(
                format!("cuMemExportToShareableHandle({name})"),
                "non-negative exported RawFd",
                raw_fd.to_string(),
                "CUDA driver returned negative shareable file descriptor",
            ));
        }
        // SAFETY: `raw_fd` is a newly created POSIX FD owned by this caller.
        Ok(unsafe { OwnedFd::from_raw_fd(raw_fd) })
    }

    /// Uploads `src` into `[byte_offset..byte_offset + src.len())` ordered on `stream` and syncs.
    pub(crate) fn copy_from_host_on_stream(
        &self,
        byte_offset: usize,
        src: &[u8],
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        self.check_range(
            byte_offset,
            src.len(),
            "VmmRegion::copy_from_host_on_stream",
        )?;
        if src.is_empty() {
            return Ok(());
        }
        self.ctx
            .ensure_same_device(stream.context(), "VmmRegion::copy_from_host_on_stream")?;
        self.ctx.bind_current()?;
        // SAFETY: Bounds were checked against `logical_bytes` and `stream.synchronize()` waits.
        let rc = unsafe {
            (self.ctx.driver().cuMemcpyHtoDAsync)(
                self.base_ptr + byte_offset as u64,
                src.as_ptr().cast::<c_void>(),
                src.len(),
                stream.raw(),
            )
        };
        self.ctx
            .driver()
            .check(rc, "cuMemcpyHtoDAsync(VmmRegion)")?;
        stream.synchronize()
    }

    /// Downloads `[byte_offset..byte_offset + dst.len())` ordered on `stream` and syncs.
    pub(crate) fn copy_to_host_on_stream(
        &self,
        byte_offset: usize,
        dst: &mut [u8],
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        self.check_range(byte_offset, dst.len(), "VmmRegion::copy_to_host_on_stream")?;
        if dst.is_empty() {
            return Ok(());
        }
        self.ctx
            .ensure_same_device(stream.context(), "VmmRegion::copy_to_host_on_stream")?;
        self.ctx.bind_current()?;
        // SAFETY: Bounds were checked against `logical_bytes` and `stream.synchronize()` waits.
        let rc = unsafe {
            (self.ctx.driver().cuMemcpyDtoHAsync)(
                dst.as_mut_ptr().cast::<c_void>(),
                self.base_ptr + byte_offset as u64,
                dst.len(),
                stream.raw(),
            )
        };
        self.ctx
            .driver()
            .check(rc, "cuMemcpyDtoHAsync(VmmRegion)")?;
        stream.synchronize()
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

fn gcd_usize(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

fn lcm_granularity(a: usize, b: usize) -> Option<usize> {
    if a == 0 || b == 0 {
        return None;
    }
    let g = gcd_usize(a, b);
    (a / g).checked_mul(b)
}

/// Queries the recommended NVLS multicast allocation granularity for a `world_size`-GPU team.
pub(crate) fn multicast_recommended_granularity(
    ctx: &CudaContext,
    world_size: u32,
    logical_bytes: usize,
) -> Result<usize, CudaError> {
    if !ctx.multicast_supported() {
        return Err(CudaError::cuda_driver(
            "cuMulticastGetGranularity",
            "CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED == 1",
            "unsupported on active device",
            "active GPU or container capability does not support hardware NVLS multicast",
        ));
    }
    let driver = ctx.driver();
    let gran_fn = driver.cuMulticastGetGranularity.ok_or_else(|| {
        CudaError::cuda_driver(
            "cuMulticastGetGranularity",
            "CUDA driver exporting cuMulticastGetGranularity",
            "unavailable",
            "NVLS multicast driver symbols are unavailable",
        )
    })?;
    let _lifecycle = ctx.lock_context_lifecycle();
    ctx.bind_current()?;
    let prop = CUmulticastObjectProp {
        numDevices: world_size,
        size: logical_bytes.max(EXPORTED_VMM_MIN_GRANULARITY),
        handleTypes: u64::from(CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR),
        flags: 0,
    };
    let mut rec: usize = 0;
    // SAFETY: `rec` and `prop` are valid stack values for `cuMulticastGetGranularity`.
    let rc = unsafe { gran_fn(&mut rec, &prop, CU_MULTICAST_GRANULARITY_RECOMMENDED) };
    driver.check(rc, "cuMulticastGetGranularity(RECOMMENDED)")?;
    let mut min_g: usize = 0;
    // SAFETY: `min_g` and `prop` are valid stack values for `cuMulticastGetGranularity`.
    let rc_min = unsafe { gran_fn(&mut min_g, &prop, CU_MULTICAST_GRANULARITY_MINIMUM) };
    driver.check(rc_min, "cuMulticastGetGranularity(MINIMUM)")?;
    Ok(rec.max(min_g).max(EXPORTED_VMM_MIN_GRANULARITY))
}

/// RAII owner of a peer GPU's exported VMM region imported via POSIX FD (`SCM_RIGHTS`) and mapped
/// into this process's local GPU virtual address space for direct NVLink/PCIe P2P loads/stores.
pub(crate) struct ImportedPeerVmm {
    ctx: Arc<CudaContext>,
    base_ptr: CUdeviceptr,
    reserved_bytes: usize,
    phys_handle: CUmemGenericAllocationHandle,
}

// SAFETY: Imported peer VMM virtual address and handle are valid across threads bound to `ctx`.
unsafe impl Send for ImportedPeerVmm {}
// SAFETY: Shared references only read immutable address/size metadata.
unsafe impl Sync for ImportedPeerVmm {}

impl ImportedPeerVmm {
    /// Imports a remote peer's POSIX-FD shareable VMM handle and maps `reserved_bytes` read-write
    /// onto `ctx`'s device.
    pub(crate) fn import_from_fd(
        ctx: Arc<CudaContext>,
        name: &str,
        fd: BorrowedFd<'_>,
        reserved_bytes: usize,
    ) -> Result<Self, CudaError> {
        let driver = ctx.driver();
        let import_fn = driver.cuMemImportFromShareableHandle.ok_or_else(|| {
            CudaError::cuda_driver(
                format!("cuMemImportFromShareableHandle({name})"),
                "CUDA driver exporting cuMemImportFromShareableHandle",
                "unavailable",
                "POSIX FD VMM import is unsupported by loaded CUDA driver",
            )
        })?;
        let raw_fd: RawFd = fd.as_raw_fd();
        let os_handle_usize = usize::try_from(raw_fd).map_err(|_| {
            CudaError::caller_api(
                format!("ImportedPeerVmm({name})"),
                "non-negative POSIX fd",
                raw_fd.to_string(),
                "invalid negative peer VMM file descriptor",
            )
        })?;
        let os_handle = std::ptr::without_provenance_mut::<c_void>(os_handle_usize);

        let (base_ptr, phys_handle) = {
            let _lifecycle = ctx.lock_context_lifecycle();
            ctx.bind_current()?;
            let mut phys_handle: CUmemGenericAllocationHandle = 0;
            // SAFETY: For `CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR`, `os_handle` carries the raw
            // FD integer value cast to `*mut c_void` per the CUDA Driver API contract.
            let rc = unsafe {
                import_fn(
                    &mut phys_handle,
                    os_handle,
                    CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR,
                )
            };
            driver.check(rc, &format!("cuMemImportFromShareableHandle({name})"))?;

            let mut base_ptr: CUdeviceptr = 0;
            // SAFETY: `base_ptr` is a valid out-pointer; `reserved_bytes` is granularity-aligned.
            let rc = unsafe {
                (driver.cuMemAddressReserve)(
                    &mut base_ptr,
                    reserved_bytes,
                    EXPORTED_VMM_MIN_GRANULARITY,
                    0,
                    0,
                )
            };
            if let Err(err) = driver.check(rc, &format!("cuMemAddressReserve(peer.{name})")) {
                // SAFETY: Releasing imported handle on reserve failure.
                let _ = unsafe { (driver.cuMemRelease)(phys_handle) };
                return Err(err);
            }

            // SAFETY: `base_ptr` and `phys_handle` are valid, matching `reserved_bytes`.
            let rc = unsafe { (driver.cuMemMap)(base_ptr, reserved_bytes, 0, phys_handle, 0) };
            if let Err(err) = driver.check(rc, &format!("cuMemMap(peer.{name})")) {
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
            // SAFETY: `[base_ptr, base_ptr + reserved_bytes)` is mapped and `access` is valid.
            let rc = unsafe { (driver.cuMemSetAccess)(base_ptr, reserved_bytes, &access, 1) };
            if let Err(err) = driver.check(rc, &format!("cuMemSetAccess(peer.{name})")) {
                release_vmm_allocation(driver, base_ptr, reserved_bytes, phys_handle, true);
                return Err(err);
            }
            (base_ptr, phys_handle)
        };

        Ok(Self {
            ctx,
            base_ptr,
            reserved_bytes,
            phys_handle,
        })
    }

    pub(crate) fn base_ptr(&self) -> u64 {
        self.base_ptr
    }
}

impl Drop for ImportedPeerVmm {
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

/// RAII owner of a hardware NVLS multicast virtual address mapping (`cuMulticastCreate` +
/// 2-barrier `cuMulticastAddDevice` / `cuMulticastBindMem` + `cuMemMap` + `cuMemSetAccess`).
pub(crate) struct MulticastMapping {
    ctx: Arc<CudaContext>,
    base_ptr: CUdeviceptr,
    reserved_bytes: usize,
    mc_handle: CUmemGenericAllocationHandle,
}

// SAFETY: Permanent multicast VA mapping is valid across threads bound to `ctx`.
unsafe impl Send for MulticastMapping {}
// SAFETY: Shared references only read immutable VA/size metadata.
unsafe impl Sync for MulticastMapping {}

impl MulticastMapping {
    /// Creates or imports an NVLS multicast object for `group_name` and binds `target_vmm` across
    /// all `world_size` ranks using the strict 2-barrier CUDA Driver protocol.
    pub(crate) fn create_and_bind(
        ctx: Arc<CudaContext>,
        name: &str,
        rank: u32,
        world_size: u32,
        target_vmm: &VmmRegion,
        mut bootstrap: Option<&mut UnixGroupBootstrap>,
    ) -> Result<Self, CudaError> {
        if !ctx.multicast_supported() {
            return Err(CudaError::cuda_driver(
                format!("MulticastMapping({name})"),
                "CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED == 1",
                "unsupported on active device",
                "active GPU or container capability does not support hardware NVLS multicast",
            ));
        }
        let driver = ctx.driver();
        let add_dev_fn = driver.cuMulticastAddDevice.ok_or_else(|| {
            CudaError::cuda_driver(
                format!("cuMulticastAddDevice({name})"),
                "CUDA driver exporting cuMulticastAddDevice",
                "unavailable",
                "cuMulticastAddDevice unavailable",
            )
        })?;
        let bind_mem_fn = driver.cuMulticastBindMem.ok_or_else(|| {
            CudaError::cuda_driver(
                format!("cuMulticastBindMem({name})"),
                "CUDA driver exporting cuMulticastBindMem",
                "unavailable",
                "cuMulticastBindMem unavailable",
            )
        })?;

        let reserved_bytes = target_vmm.reserved_bytes();
        let gran = multicast_recommended_granularity(&ctx, world_size, reserved_bytes)?;
        if !reserved_bytes.is_multiple_of(gran) {
            return Err(CudaError::cuda_driver(
                format!("MulticastMapping({name})"),
                format!("target VMM reserved_bytes multiple of {gran}"),
                reserved_bytes.to_string(),
                "exported target VMM size is not aligned to NVLS multicast granularity",
            ));
        }

        let mc_handle = create_or_import_multicast_handle(
            &ctx,
            name,
            rank,
            world_size,
            reserved_bytes,
            bootstrap.as_deref_mut(),
        )?;

        // Step 1: Every rank adds its local GPU to the multicast team, then Barrier 1.
        {
            let _lifecycle = ctx.lock_context_lifecycle();
            ctx.bind_current()?;
            // SAFETY: `mc_handle` is a valid multicast handle and `device_ordinal` is active.
            let rc = unsafe { add_dev_fn(mc_handle, ctx.device_ordinal()) };
            if let Err(err) = driver.check(rc, &format!("cuMulticastAddDevice({name})")) {
                // SAFETY: Releasing multicast handle on add-device error.
                let _ = unsafe { (driver.cuMemRelease)(mc_handle) };
                return Err(err);
            }
        }
        if let Some(boot) = bootstrap.as_deref_mut()
            && let Err(err) = boot.barrier()
        {
            // SAFETY: Releasing multicast handle on barrier failure.
            let _ = unsafe { (driver.cuMemRelease)(mc_handle) };
            return Err(err);
        }

        // Step 2: Every rank binds its local exported VMM physical handle and maps the multicast VA.
        let base_ptr = bind_and_map_multicast_va(
            &ctx,
            name,
            mc_handle,
            target_vmm.phys_handle(),
            reserved_bytes,
            gran,
            bind_mem_fn,
        )?;
        let mapping = Self {
            ctx,
            base_ptr,
            reserved_bytes,
            mc_handle,
        };

        // Step 3: Barrier 2 ensures every rank has bound & mapped before any multimem kernel launches.
        if let Some(boot) = bootstrap {
            boot.barrier()?;
        }

        Ok(mapping)
    }

    pub(crate) fn base_ptr(&self) -> u64 {
        self.base_ptr
    }
}

fn create_or_import_multicast_handle(
    ctx: &CudaContext,
    name: &str,
    rank: u32,
    world_size: u32,
    reserved_bytes: usize,
    bootstrap: Option<&mut UnixGroupBootstrap>,
) -> Result<CUmemGenericAllocationHandle, CudaError> {
    let driver = ctx.driver();
    if rank == 0 {
        let create_fn = driver.cuMulticastCreate.ok_or_else(|| {
            CudaError::cuda_driver(
                format!("cuMulticastCreate({name})"),
                "CUDA driver exporting cuMulticastCreate",
                "unavailable",
                "cuMulticastCreate unavailable",
            )
        })?;
        let export_fn = driver.cuMemExportToShareableHandle.ok_or_else(|| {
            CudaError::cuda_driver(
                format!("cuMemExportToShareableHandle(mc.{name})"),
                "CUDA driver exporting cuMemExportToShareableHandle",
                "unavailable",
                "cuMemExportToShareableHandle unavailable",
            )
        })?;
        let prop = CUmulticastObjectProp {
            numDevices: world_size,
            size: reserved_bytes,
            handleTypes: if world_size > 1 {
                u64::from(CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR)
            } else {
                0
            },
            flags: 0,
        };
        let _lifecycle = ctx.lock_context_lifecycle();
        ctx.bind_current()?;
        let mut h: CUmemGenericAllocationHandle = 0;
        // SAFETY: `h` and `prop` are valid stack values with aligned `size`.
        let rc = unsafe { create_fn(&mut h, &prop) };
        driver.check(rc, &format!("cuMulticastCreate({name})"))?;
        drop(_lifecycle);

        if world_size > 1 {
            let mut raw_fd: c_int = -1;
            // SAFETY: `raw_fd` is a valid stack out-parameter for POSIX FD export.
            let rc_exp = unsafe {
                export_fn(
                    (&mut raw_fd as *mut c_int).cast::<c_void>(),
                    h,
                    CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR,
                    0,
                )
            };
            if let Err(err) =
                driver.check(rc_exp, &format!("cuMemExportToShareableHandle(mc.{name})"))
            {
                // SAFETY: Releasing newly created multicast handle on export error.
                let _ = unsafe { (driver.cuMemRelease)(h) };
                return Err(err);
            }
            if raw_fd < 0 {
                // SAFETY: Releasing newly created multicast handle when driver returned invalid FD.
                let _ = unsafe { (driver.cuMemRelease)(h) };
                return Err(CudaError::cuda_driver(
                    format!("cuMemExportToShareableHandle(mc.{name})"),
                    "non-negative POSIX file descriptor",
                    raw_fd.to_string(),
                    "CUDA driver returned negative POSIX FD for multicast object",
                ));
            }
            // SAFETY: `raw_fd` is non-negative and newly returned by `cuMemExportToShareableHandle`.
            let owned_fd = unsafe { OwnedFd::from_raw_fd(raw_fd) };
            let boot = bootstrap.ok_or_else(|| {
                // SAFETY: Releasing newly created multicast handle on missing bootstrap.
                let _ = unsafe { (driver.cuMemRelease)(h) };
                CudaError::caller_api(
                    format!("MulticastMapping({name})"),
                    "UnixGroupBootstrap for multi-rank multicast",
                    "missing",
                    "multi-rank multicast buffer requires UnixGroupBootstrap",
                )
            })?;
            if let Err(err) = boot.broadcast_fd_from_root(Some(owned_fd.as_fd())) {
                // SAFETY: Releasing newly created multicast handle on IPC failure.
                let _ = unsafe { (driver.cuMemRelease)(h) };
                return Err(err);
            }
        }
        Ok(h)
    } else {
        let import_fn = driver.cuMemImportFromShareableHandle.ok_or_else(|| {
            CudaError::cuda_driver(
                format!("cuMemImportFromShareableHandle(mc.{name})"),
                "CUDA driver exporting cuMemImportFromShareableHandle",
                "unavailable",
                "cuMemImportFromShareableHandle unavailable",
            )
        })?;
        let boot = bootstrap.ok_or_else(|| {
            CudaError::caller_api(
                format!("MulticastMapping({name})"),
                "UnixGroupBootstrap for multi-rank multicast",
                "missing",
                "multi-rank multicast buffer requires UnixGroupBootstrap",
            )
        })?;
        let imported_fd = boot.broadcast_fd_from_root(None)?.ok_or_else(|| {
            CudaError::cuda_driver(
                format!("MulticastMapping({name})"),
                "received root multicast POSIX fd",
                "None",
                "non-root rank received no multicast FD from rank 0",
            )
        })?;
        let os_usize = usize::try_from(imported_fd.as_raw_fd()).map_err(|_| {
            CudaError::cuda_driver(
                format!("MulticastMapping({name})"),
                "non-negative multicast fd",
                imported_fd.as_raw_fd().to_string(),
                "invalid negative multicast FD",
            )
        })?;
        let os_handle = std::ptr::without_provenance_mut::<c_void>(os_usize);
        let _lifecycle = ctx.lock_context_lifecycle();
        ctx.bind_current()?;
        let mut h: CUmemGenericAllocationHandle = 0;
        // SAFETY: `os_handle` carries the imported POSIX FD integer value per CUDA Driver API.
        let rc = unsafe { import_fn(&mut h, os_handle, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) };
        driver.check(rc, &format!("cuMemImportFromShareableHandle(mc.{name})"))?;
        Ok(h)
    }
}

fn bind_and_map_multicast_va(
    ctx: &CudaContext,
    name: &str,
    mc_handle: CUmemGenericAllocationHandle,
    target_phys_handle: CUmemGenericAllocationHandle,
    reserved_bytes: usize,
    gran: usize,
    bind_mem_fn: unsafe extern "C" fn(
        CUmemGenericAllocationHandle,
        usize,
        CUmemGenericAllocationHandle,
        usize,
        usize,
        u64,
    ) -> CUresult,
) -> Result<CUdeviceptr, CudaError> {
    let driver = ctx.driver();
    let _lifecycle = ctx.lock_context_lifecycle();
    ctx.bind_current()?;
    // SAFETY: All devices have been added before Barrier 1; sizes match `reserved_bytes`.
    let rc = unsafe { bind_mem_fn(mc_handle, 0, target_phys_handle, 0, reserved_bytes, 0) };
    if let Err(err) = driver.check(rc, &format!("cuMulticastBindMem({name})")) {
        // SAFETY: Releasing multicast handle on bind failure.
        let _ = unsafe { (driver.cuMemRelease)(mc_handle) };
        return Err(err);
    }

    let mut base_ptr: CUdeviceptr = 0;
    // SAFETY: `base_ptr` is a valid out-pointer; `reserved_bytes` is `gran`-aligned.
    let rc = unsafe { (driver.cuMemAddressReserve)(&mut base_ptr, reserved_bytes, gran, 0, 0) };
    if let Err(err) = driver.check(rc, &format!("cuMemAddressReserve(mc.{name})")) {
        if let Some(unbind_fn) = driver.cuMulticastUnbind {
            // SAFETY: Unbinding local device before releasing multicast handle.
            let _ = unsafe { unbind_fn(mc_handle, ctx.device_ordinal(), 0, reserved_bytes) };
        }
        // SAFETY: Releasing multicast handle on reserve failure.
        let _ = unsafe { (driver.cuMemRelease)(mc_handle) };
        return Err(err);
    }

    // SAFETY: Mapping `mc_handle` onto reserved VA range `[base_ptr, +reserved_bytes)`.
    let rc = unsafe { (driver.cuMemMap)(base_ptr, reserved_bytes, 0, mc_handle, 0) };
    if let Err(err) = driver.check(rc, &format!("cuMemMap(mc.{name})")) {
        if let Some(unbind_fn) = driver.cuMulticastUnbind {
            // SAFETY: Unbinding local device before releasing multicast handle.
            let _ = unsafe { unbind_fn(mc_handle, ctx.device_ordinal(), 0, reserved_bytes) };
        }
        release_vmm_allocation(driver, base_ptr, reserved_bytes, mc_handle, false);
        return Err(err);
    }

    let access = CUmemAccessDesc {
        location: CUmemLocation {
            r#type: CU_MEM_LOCATION_TYPE_DEVICE,
            id: ctx.device_ordinal(),
        },
        flags: CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
    };
    // SAFETY: Enabling RW access on mapped multicast VA range for this device.
    let rc = unsafe { (driver.cuMemSetAccess)(base_ptr, reserved_bytes, &access, 1) };
    if let Err(err) = driver.check(rc, &format!("cuMemSetAccess(mc.{name})")) {
        // SAFETY: Unmapping multicast VA on failure.
        let _ = unsafe { (driver.cuMemUnmap)(base_ptr, reserved_bytes) };
        if let Some(unbind_fn) = driver.cuMulticastUnbind {
            // SAFETY: Unbinding local device on failure.
            let _ = unsafe { unbind_fn(mc_handle, ctx.device_ordinal(), 0, reserved_bytes) };
        }
        release_vmm_allocation(driver, base_ptr, reserved_bytes, mc_handle, false);
        return Err(err);
    }
    Ok(base_ptr)
}

impl Drop for MulticastMapping {
    fn drop(&mut self) {
        let _lifecycle = self.ctx.lock_context_lifecycle();
        if self.ctx.bind_current().is_ok() {
            let driver = self.ctx.driver();
            // SAFETY: Unmapping multicast VA prior to unbind and release.
            let _ = unsafe { (driver.cuMemUnmap)(self.base_ptr, self.reserved_bytes) };
            if let Some(unbind_fn) = driver.cuMulticastUnbind {
                // SAFETY: Unbinding local GPU physical memory from multicast object.
                let _ = unsafe {
                    unbind_fn(
                        self.mc_handle,
                        self.ctx.device_ordinal(),
                        0,
                        self.reserved_bytes,
                    )
                };
            }
            // SAFETY: Releasing multicast handle after unmapping and unbinding.
            let _ = unsafe { (driver.cuMemRelease)(self.mc_handle) };
            // SAFETY: Freeing unmapped multicast VA reservation.
            let _ = unsafe { (driver.cuMemAddressFree)(self.base_ptr, self.reserved_bytes) };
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

/// Page-locked host staging or device-mapped weight buffer bound best-effort to the GPU's local
/// NUMA node and guaranteed fully initialized before any byte slice view is exposed.
pub(crate) struct PinnedHostBuffer {
    ctx: Arc<CudaContext>,
    ptr: *mut u8,
    size_bytes: usize,
    device_ptr: Option<CUdeviceptr>,
    backing: PinnedBacking,
}

// SAFETY: Pinned host memory allocated with `CU_MEMHOSTALLOC_PORTABLE` or registered with
// `CU_MEMHOSTREGISTER_PORTABLE` can be transferred across threads.
unsafe impl Send for PinnedHostBuffer {}

impl PinnedHostBuffer {
    /// Allocates `size_bytes` (`>= 1`) of zero-initialized page-locked host memory.
    pub(crate) fn alloc(ctx: Arc<CudaContext>, size_bytes: usize) -> Result<Self, CudaError> {
        Self::alloc_internal(ctx, size_bytes, false, |_| Ok(()))
    }

    /// Allocates `size_bytes` (`>= 1`) of NUMA-local, device-mapped (`UVA`) page-locked host
    /// memory, resolves its permanent GPU `CUdeviceptr`, and populates its bytes in place via
    /// `populate` (called exactly once with `1x` peak host RAM).
    pub(crate) fn alloc_device_mapped_with<F>(
        ctx: Arc<CudaContext>,
        size_bytes: usize,
        populate: F,
    ) -> Result<Self, CudaError>
    where
        F: FnOnce(&mut [u8]) -> Result<(), CudaError>,
    {
        Self::alloc_internal(ctx, size_bytes, true, populate)
    }

    fn alloc_internal<F>(
        ctx: Arc<CudaContext>,
        size_bytes: usize,
        device_mapped: bool,
        populate: F,
    ) -> Result<Self, CudaError>
    where
        F: FnOnce(&mut [u8]) -> Result<(), CudaError>,
    {
        if size_bytes == 0 {
            return Err(CudaError::caller_api(
                "PinnedHostBuffer::alloc",
                "size_bytes >= 1",
                "0",
                "pinned host buffer size must be positive",
            ));
        }
        ctx.bind_current()?;

        let reg_flags = if device_mapped {
            CU_MEMHOSTREGISTER_PORTABLE | CU_MEMHOSTREGISTER_DEVICEMAP
        } else {
            CU_MEMHOSTREGISTER_PORTABLE
        };
        let alloc_flags = if device_mapped {
            CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP
        } else {
            CU_MEMHOSTALLOC_PORTABLE
        };

        let mut buf = if let (Some(node), Some(reg_fn), Some(_unreg_fn)) = (
            ctx.numa_node(),
            ctx.driver().cuMemHostRegister,
            ctx.driver().cuMemHostUnregister,
        ) && let Some(registered) =
            try_alloc_numa_registered_mmap(&ctx, reg_fn, size_bytes, node, reg_flags)
        {
            registered
        } else {
            let mut raw: *mut c_void = std::ptr::null_mut();
            {
                let _lifecycle = ctx.lock_context_lifecycle();
                ctx.bind_current()?;
                // SAFETY: `raw` is a valid stack out-pointer and `size_bytes >= 1`.
                let rc =
                    unsafe { (ctx.driver().cuMemHostAlloc)(&mut raw, size_bytes, alloc_flags) };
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
            // SAFETY: `raw` points to `size_bytes` exclusively owned writable host bytes returned
            // by `cuMemHostAlloc`; zero-initializing here ensures `as_slice`/`as_mut_slice` never
            // expose uninitialized bytes.
            unsafe {
                std::ptr::write_bytes(raw as *mut u8, 0, size_bytes);
            }
            Self {
                ctx,
                ptr: raw as *mut u8,
                size_bytes,
                device_ptr: None,
                backing: PinnedBacking::CudaHostAlloc,
            }
        };

        if device_mapped {
            let dptr = {
                let _lifecycle = buf.ctx.lock_context_lifecycle();
                buf.ctx.bind_current()?;
                let mut dptr: CUdeviceptr = 0;
                // SAFETY: `buf.ptr` is a live host-pinned pointer registered/allocated with
                // `DEVICEMAP` on `buf.ctx`, and `dptr` is a valid aligned out-pointer.
                let rc = unsafe {
                    (buf.ctx.driver().cuMemHostGetDevicePointer)(
                        &mut dptr,
                        buf.ptr as *mut c_void,
                        0,
                    )
                };
                buf.ctx.driver().check(rc, "cuMemHostGetDevicePointer_v2")?;
                dptr
            };
            if dptr == 0 {
                return Err(CudaError::cuda_driver(
                    "cuMemHostGetDevicePointer_v2",
                    "non-zero device pointer",
                    "0",
                    "cuMemHostGetDevicePointer_v2 returned null device pointer",
                ));
            }
            buf.device_ptr = Some(dptr);
        }

        populate(buf.as_mut_slice())?;
        Ok(buf)
    }

    pub(super) fn context(&self) -> &Arc<CudaContext> {
        &self.ctx
    }

    /// Permanent GPU device virtual address when allocated via [`Self::alloc_device_mapped_with`].
    pub(crate) fn device_ptr(&self) -> Option<u64> {
        self.device_ptr
    }

    /// Shared byte slice view over the full initialized pinned buffer.
    pub(crate) fn as_slice(&self) -> &[u8] {
        // SAFETY: `self.ptr` points to `self.size_bytes` initialized pinned host bytes valid for
        // the lifetime of `&self`.
        unsafe { std::slice::from_raw_parts(self.ptr, self.size_bytes) }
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
    reg_flags: libc::c_uint,
) -> Option<PinnedHostBuffer> {
    // SAFETY: `sysconf(_SC_PAGESIZE)` is a thread-safe POSIX query taking no pointers.
    let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    let page_size = usize::try_from(page_size).ok().filter(|&p| p > 0)?;
    let map_len = size_bytes.checked_next_multiple_of(page_size)?;

    // SAFETY: Anonymous private read-write mapping of `map_len` bytes, page-aligned and
    // guaranteed zero-initialized by the OS kernel.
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

    let rc = {
        let _lifecycle = ctx.lock_context_lifecycle();
        let _ = ctx.bind_current();
        // SAFETY: `[raw, raw + map_len)` is page-aligned anonymous writable host memory on active
        // `ctx`; registration faults and pins the zeroed pages under the active `mbind` policy.
        unsafe { reg_fn(raw, map_len, reg_flags) }
    };
    if rc != CUDA_SUCCESS {
        // SAFETY: Registration failed; release the anonymous mapping cleanly before fallback.
        unsafe {
            let _ = libc::munmap(raw, map_len);
        }
        return None;
    }

    Some(PinnedHostBuffer {
        ctx: Arc::clone(ctx),
        ptr: raw as *mut u8,
        size_bytes,
        device_ptr: None,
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
        let ctx =
            CudaContext::new(0).expect("GPU 0 must be available for veriengine-cuda gpu_tests");
        let mut pinned = PinnedHostBuffer::alloc(ctx, 8192).expect("alloc pinned host buffer");
        assert!(
            pinned.as_mut_slice().iter().all(|&b| b == 0),
            "PinnedHostBuffer must be zero-initialized before exposing &mut [u8]"
        );
    }
}
