//! Minimal CUDA runtime async DMA & pinned host staging helpers bridging
//! external GPU tensor pointers (PyTorch / vLLM paged KV caches) and VeriCache
//! managed GPU HBM / CUDA-pinned Host DRAM frames.

use core::ffi::{c_char, c_int, c_uint, c_void};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::device_copy::{
    BlockingEvent, CopyBatch, CopyDirection, ExternalDeviceCopy, PinnedHostBuffer,
};

const CUDA_MEMCPY_HOST_TO_DEVICE: c_int = 1;
const CUDA_MEMCPY_DEVICE_TO_HOST: c_int = 2;
const CUDA_MEMCPY_DEVICE_TO_DEVICE: c_int = 3;

const CUDA_EVENT_BLOCKING_SYNC: c_uint = 0x01;
const CUDA_EVENT_DISABLE_TIMING: c_uint = 0x02;

const CUDA_MEM_LOCATION_TYPE_NONE: c_int = 0;
const CUDA_MEMCPY_SRC_ACCESS_ORDER_STREAM: c_int = 1;
const CUDA_MEMCPY_SRC_ACCESS_ORDER_ANY: c_int = 3;
const CUDA_MEMCPY_FLAG_PREFER_OVERLAP_WITH_COMPUTE: c_uint = 0x1;
const CUDA_ERROR_NOT_SUPPORTED: c_int = 801;

#[repr(C)]
#[derive(Clone, Copy)]
struct CudaMemLocation {
    kind: c_int,
    id: c_int,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CudaMemcpyAttributes {
    src_access_order: c_int,
    src_loc_hint: CudaMemLocation,
    dst_loc_hint: CudaMemLocation,
    flags: c_uint,
}

type CudaMemcpyBatchAsyncFn = unsafe extern "C" fn(
    dsts: *const *mut c_void,
    srcs: *const *const c_void,
    sizes: *const usize,
    count: usize,
    attrs: *mut CudaMemcpyAttributes,
    attrs_idxs: *mut usize,
    num_attrs: usize,
    stream: *mut c_void,
) -> c_int;

const RTLD_NOW: c_int = 2;
const RTLD_GLOBAL: c_int = 0x100;

type CudaMemcpyAsyncFn = unsafe extern "C" fn(
    dst: *mut c_void,
    src: *const c_void,
    count: usize,
    kind: c_int,
    stream: *mut c_void,
) -> c_int;
type CudaStreamSynchronizeFn = unsafe extern "C" fn(stream: *mut c_void) -> c_int;
type CudaEventCreateWithFlagsFn =
    unsafe extern "C" fn(event: *mut *mut c_void, flags: c_uint) -> c_int;
type CudaEventDestroyFn = unsafe extern "C" fn(event: *mut c_void) -> c_int;
type CudaEventRecordFn = unsafe extern "C" fn(event: *mut c_void, stream: *mut c_void) -> c_int;
type CudaEventSynchronizeFn = unsafe extern "C" fn(event: *mut c_void) -> c_int;
type CudaHostAllocFn =
    unsafe extern "C" fn(ptr: *mut *mut c_void, size: usize, flags: c_uint) -> c_int;
type CudaFreeHostFn = unsafe extern "C" fn(ptr: *mut c_void) -> c_int;
type CudaRuntimeGetVersionFn = unsafe extern "C" fn(runtime_version: *mut c_int) -> c_int;
type CudaDriverGetVersionFn = unsafe extern "C" fn(driver_version: *mut c_int) -> c_int;
type CudaSetDeviceFn = unsafe extern "C" fn(device: c_int) -> c_int;

unsafe extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

struct CudartApi {
    memcpy_async: CudaMemcpyAsyncFn,
    stream_synchronize: CudaStreamSynchronizeFn,
    event_create_with_flags: CudaEventCreateWithFlagsFn,
    event_destroy: CudaEventDestroyFn,
    event_record: CudaEventRecordFn,
    event_synchronize: CudaEventSynchronizeFn,
    host_alloc: CudaHostAllocFn,
    free_host: CudaFreeHostFn,
    runtime_get_version: CudaRuntimeGetVersionFn,
    driver_get_version: CudaDriverGetVersionFn,
    set_device: CudaSetDeviceFn,
    batch_copy: Option<CudaMemcpyBatchAsyncFn>,
}

static CUDART_API: OnceLock<Option<CudartApi>> = OnceLock::new();
static BATCH_COPY_UNSUPPORTED: AtomicBool = AtomicBool::new(false);

unsafe fn load_sym<T: Copy>(handle: *mut c_void, name: &core::ffi::CStr) -> Option<T> {
    let sym = unsafe { dlsym(handle, name.as_ptr()) };
    if sym.is_null() {
        None
    } else {
        Some(unsafe { core::mem::transmute_copy::<*mut c_void, T>(&sym) })
    }
}

fn cudart() -> Option<&'static CudartApi> {
    CUDART_API
        .get_or_init(|| unsafe {
            let candidates: [&core::ffi::CStr; 5] = [
                c"libcudart.so",
                c"libcudart.so.13",
                c"libcudart.so.12",
                c"/usr/local/cuda/lib64/libcudart.so",
                c"/usr/local/cuda/targets/x86_64-linux/lib/libcudart.so",
            ];
            let mut handle: *mut c_void = core::ptr::null_mut();
            if dlsym(core::ptr::null_mut(), c"cudaMemcpyAsync".as_ptr()).is_null() {
                for cand in candidates {
                    let h = dlopen(cand.as_ptr(), RTLD_NOW | RTLD_GLOBAL);
                    if !h.is_null() {
                        handle = h;
                        break;
                    }
                }
                if handle.is_null() {
                    return None;
                }
            }
            let api = CudartApi {
                memcpy_async: load_sym(handle, c"cudaMemcpyAsync")?,
                stream_synchronize: load_sym(handle, c"cudaStreamSynchronize")?,
                event_create_with_flags: load_sym(handle, c"cudaEventCreateWithFlags")?,
                event_destroy: load_sym(handle, c"cudaEventDestroy")?,
                event_record: load_sym(handle, c"cudaEventRecord")?,
                event_synchronize: load_sym(handle, c"cudaEventSynchronize")?,
                host_alloc: load_sym(handle, c"cudaHostAlloc")?,
                free_host: load_sym(handle, c"cudaFreeHost")?,
                runtime_get_version: load_sym(handle, c"cudaRuntimeGetVersion")?,
                driver_get_version: load_sym(handle, c"cudaDriverGetVersion")?,
                set_device: load_sym(handle, c"cudaSetDevice")?,
                batch_copy: None,
            };
            let mut rt_ver: c_int = 0;
            let mut drv_ver: c_int = 0;
            let rc_rt = (api.runtime_get_version)(&mut rt_ver);
            let rc_drv = (api.driver_get_version)(&mut drv_ver);
            // CUDA 13.0+ uses the 8-argument `cudaMemcpyBatchAsync` ABI (removed `failIdx`).
            let batch_copy = if rc_rt == 0 && rc_drv == 0 && rt_ver >= 13_000 && drv_ver >= 13_000 {
                load_sym(handle, c"cudaMemcpyBatchAsync")
            } else {
                None
            };
            Some(CudartApi { batch_copy, ..api })
        })
        .as_ref()
}

/// Reusable blocking-sync CUDA event so waiting on async DMA yields the CPU
/// instead of spinning at 100% CPU on the worker thread.
pub(crate) struct BlockingCudaEvent {
    ev: *mut c_void,
}

impl BlockingEvent for BlockingCudaEvent {
    fn new() -> Result<Self, i32> {
        let api = cudart().ok_or(-1)?;
        let mut ev: *mut c_void = core::ptr::null_mut();
        let rc = unsafe {
            (api.event_create_with_flags)(
                &mut ev,
                CUDA_EVENT_BLOCKING_SYNC | CUDA_EVENT_DISABLE_TIMING,
            )
        };
        if rc != 0 || ev.is_null() {
            return Err(if rc != 0 { rc } else { -1 });
        }
        Ok(Self { ev })
    }

    fn record(&self, cuda_stream_ptr: usize) -> Result<(), i32> {
        let api = cudart().ok_or(-1)?;
        let stream = cuda_stream_ptr as *mut c_void;
        let rc = unsafe { (api.event_record)(self.ev, stream) };
        if rc != 0 { Err(rc) } else { Ok(()) }
    }

    fn synchronize(&self) -> Result<(), i32> {
        let api = cudart().ok_or(-1)?;
        let rc = unsafe { (api.event_synchronize)(self.ev) };
        if rc != 0 { Err(rc) } else { Ok(()) }
    }

    fn record_and_sync(&self, cuda_stream_ptr: usize) -> Result<(), i32> {
        let api = cudart().ok_or(-1)?;
        let stream = cuda_stream_ptr as *mut c_void;
        let rc = unsafe { (api.event_record)(self.ev, stream) };
        if rc != 0 {
            return Err(rc);
        }
        let rc2 = unsafe { (api.event_synchronize)(self.ev) };
        if rc2 != 0 {
            return Err(rc2);
        }
        Ok(())
    }
}

impl Drop for BlockingCudaEvent {
    fn drop(&mut self) {
        if !self.ev.is_null() {
            if let Some(api) = cudart() {
                unsafe {
                    let _ = (api.event_destroy)(self.ev);
                }
            }
            self.ev = core::ptr::null_mut();
        }
    }
}

/// Reusable CUDA page-locked host staging buffer for batched D2H DMA.
pub(crate) struct PinnedHostBuf {
    ptr: *mut u8,
    cap: usize,
}

impl PinnedHostBuffer for PinnedHostBuf {
    fn new() -> Self {
        Self {
            ptr: core::ptr::null_mut(),
            cap: 0,
        }
    }

    fn ensure_capacity(&mut self, bytes: usize) -> Result<(), i32> {
        if bytes <= self.cap {
            return Ok(());
        }
        let api = cudart().ok_or(-1)?;
        self.free();
        let mut raw: *mut c_void = core::ptr::null_mut();
        let rc = unsafe { (api.host_alloc)(&mut raw, bytes, 0) };
        if rc != 0 || raw.is_null() {
            return Err(if rc != 0 { rc } else { -1 });
        }
        self.ptr = raw as *mut u8;
        self.cap = bytes;
        Ok(())
    }

    fn addr(&self) -> usize {
        self.ptr as usize
    }

    fn as_slice(&self, len: usize) -> &[u8] {
        debug_assert!(len <= self.cap);
        unsafe { core::slice::from_raw_parts(self.ptr, len) }
    }

    fn as_mut_slice(&mut self, len: usize) -> &mut [u8] {
        debug_assert!(len <= self.cap);
        unsafe { core::slice::from_raw_parts_mut(self.ptr, len) }
    }
}

impl PinnedHostBuf {
    fn free(&mut self) {
        if !self.ptr.is_null() {
            if let Some(api) = cudart() {
                unsafe {
                    let _ = (api.free_host)(self.ptr as *mut c_void);
                }
            }
            self.ptr = core::ptr::null_mut();
            self.cap = 0;
        }
    }
}

impl Drop for PinnedHostBuf {
    fn drop(&mut self) {
        self.free();
    }
}

/// Reusable descriptor arrays for submitting batched hardware Copy Engine DMA
/// transfers via CUDA 13.0 `cudaMemcpyBatchAsync` (with automatic fallback to
/// `cudaMemcpyAsync` for single copies, legacy stream 0, or pre-13.0 runtimes).
pub(crate) struct BatchCopyBuf {
    dsts: Vec<*mut c_void>,
    srcs: Vec<*const c_void>,
    sizes: Vec<usize>,
    kinds: Vec<c_int>,
    /// True iff every queued copy is `CUDA_MEMCPY_HOST_TO_DEVICE` (read-only leased
    /// pinned host frames with no prior stream writers, allowing `srcAccessOrder = Any`).
    all_h2d: bool,
}

impl CopyBatch for BatchCopyBuf {
    fn new() -> Self {
        Self {
            dsts: Vec::new(),
            srcs: Vec::new(),
            sizes: Vec::new(),
            kinds: Vec::new(),
            all_h2d: true,
        }
    }

    fn clear(&mut self) {
        self.dsts.clear();
        self.srcs.clear();
        self.sizes.clear();
        self.kinds.clear();
        self.all_h2d = true;
    }

    fn is_empty(&self) -> bool {
        self.sizes.is_empty()
    }

    fn push(
        &mut self,
        dst_addr: usize,
        src_addr: usize,
        len: usize,
        direction: CopyDirection,
    ) -> Result<(), i32> {
        if len == 0 {
            return Ok(());
        }
        if dst_addr == 0 || src_addr == 0 {
            return Err(-1);
        }
        self.dsts.push(dst_addr as *mut c_void);
        self.srcs.push(src_addr as *const c_void);
        self.sizes.push(len);
        let kind = cuda_memcpy_kind(direction);
        self.kinds.push(kind);
        if kind != CUDA_MEMCPY_HOST_TO_DEVICE {
            self.all_h2d = false;
        }
        Ok(())
    }
}

#[inline]
fn cuda_memcpy_kind(direction: CopyDirection) -> c_int {
    match direction {
        CopyDirection::HostToDevice => CUDA_MEMCPY_HOST_TO_DEVICE,
        CopyDirection::DeviceToHost => CUDA_MEMCPY_DEVICE_TO_HOST,
        CopyDirection::DeviceToDevice => CUDA_MEMCPY_DEVICE_TO_DEVICE,
    }
}

pub(crate) struct CudaDeviceCopy;

impl ExternalDeviceCopy for CudaDeviceCopy {
    type Batch = BatchCopyBuf;
    type Event = BlockingCudaEvent;
    type Staging = PinnedHostBuf;

    fn set_device(device_id: i32) -> Result<(), i32> {
        let api = cudart().ok_or(-1)?;
        let rc = unsafe { (api.set_device)(device_id as c_int) };
        if rc != 0 { Err(rc) } else { Ok(()) }
    }

    fn memcpy_async(
        dst_addr: usize,
        src_addr: usize,
        len: usize,
        direction: CopyDirection,
        cuda_stream_ptr: usize,
    ) -> Result<(), i32> {
        if len == 0 {
            return Ok(());
        }
        if dst_addr == 0 || src_addr == 0 {
            return Err(-1);
        }
        let api = cudart().ok_or(-1)?;
        let stream = cuda_stream_ptr as *mut c_void;
        let rc = unsafe {
            (api.memcpy_async)(
                dst_addr as *mut c_void,
                src_addr as *const c_void,
                len,
                cuda_memcpy_kind(direction),
                stream,
            )
        };
        if rc != 0 {
            return Err(rc);
        }
        Ok(())
    }

    fn memcpy_batch_async(
        batch: &BatchCopyBuf,
        cuda_stream_ptr: usize,
    ) -> Result<bool, (i32, bool)> {
        let count = batch.sizes.len();
        if count == 0 {
            return Ok(false);
        }
        let api = cudart().ok_or((-1, false))?;
        let stream = cuda_stream_ptr as *mut c_void;

        // CUDA 13.0 `cudaMemcpyBatchAsync` requires a non-NULL stream and amortizes
        // launch overhead when submitting multiple copies in one driver call.
        if count > 1
            && cuda_stream_ptr != 0
            && !BATCH_COPY_UNSUPPORTED.load(Ordering::Relaxed)
            && let Some(batch_fn) = api.batch_copy
        {
            // Pure H2D LOAD from verified read-leased PinnedHost frames has no prior
            // GPU writers on `stream`, so `Any` lets CUDA 13.0 relax source ordering.
            // SAVE (D2H) and any batch containing GPU HBM/GDR sources (D2D) MUST stay
            // strictly `Stream`-ordered.
            let src_access_order = if batch.all_h2d {
                CUDA_MEMCPY_SRC_ACCESS_ORDER_ANY
            } else {
                CUDA_MEMCPY_SRC_ACCESS_ORDER_STREAM
            };
            let mut attr = CudaMemcpyAttributes {
                src_access_order,
                src_loc_hint: CudaMemLocation {
                    kind: CUDA_MEM_LOCATION_TYPE_NONE,
                    id: 0,
                },
                dst_loc_hint: CudaMemLocation {
                    kind: CUDA_MEM_LOCATION_TYPE_NONE,
                    id: 0,
                },
                flags: CUDA_MEMCPY_FLAG_PREFER_OVERLAP_WITH_COMPUTE,
            };
            let mut attr_idx: usize = 0;
            let rc = unsafe {
                batch_fn(
                    batch.dsts.as_ptr(),
                    batch.srcs.as_ptr(),
                    batch.sizes.as_ptr(),
                    count,
                    &mut attr,
                    &mut attr_idx,
                    1,
                    stream,
                )
            };
            if rc == 0 {
                return Ok(true);
            }
            if rc == CUDA_ERROR_NOT_SUPPORTED {
                BATCH_COPY_UNSUPPORTED.store(true, Ordering::Relaxed);
            } else {
                return Err((rc, true));
            }
        }

        let mut submitted = false;
        for i in 0..count {
            let rc = unsafe {
                (api.memcpy_async)(
                    batch.dsts[i],
                    batch.srcs[i],
                    batch.sizes[i],
                    batch.kinds[i],
                    stream,
                )
            };
            if rc != 0 {
                return Err((rc, submitted));
            }
            submitted = true;
        }
        Ok(submitted)
    }

    fn stream_synchronize(cuda_stream_ptr: usize) -> Result<(), i32> {
        let api = cudart().ok_or(-1)?;
        let stream = cuda_stream_ptr as *mut c_void;
        let rc = unsafe { (api.stream_synchronize)(stream) };
        if rc != 0 {
            return Err(rc);
        }
        Ok(())
    }
}
