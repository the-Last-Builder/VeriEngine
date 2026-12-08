//! CUDA Driver ABI (runtime `dlopen("libcuda.so.1")`, zero build-time CUDA linkage)
//! and hardware premises for CUDA streams, events, memory, and GPUDirect RDMA visibility.
use super::*;
use crate::context::DmaKeepAlive;
use crate::memory::DeviceAddr;
use std::any::Any;
use std::collections::BTreeMap;
use std::ffi::{c_char, c_int, c_void};
use std::fmt;
use std::num::NonZeroUsize;
use std::ptr;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

const RTLD_LAZY: c_int = 1;
const RTLD_LOCAL: c_int = 0;

const CU_POINTER_ATTRIBUTE_MEMORY_TYPE: i32 = 2;
const CU_POINTER_ATTRIBUTE_SYNC_MEMOPS: i32 = 6;
const CU_MEMORYTYPE_HOST: u32 = 1;
const DEV_ATTR_GDR_FLUSH_WRITES_OPTIONS: i32 = 117;
const DEV_ATTR_GDR_WRITES_ORDERING: i32 = 118;
const GDR_FLUSH_WRITES_OPTION_HOST: i32 = 1;
const GDR_FLUSH_TARGET_CURRENT_CTX: i32 = 0;
const GDR_FLUSH_SCOPE_TO_OWNER: i32 = 100;
const STREAM_NON_BLOCKING: u32 = 1;
const EVENT_DISABLE_TIMING: u32 = 2;
const HOST_REGISTER_PORTABLE: u32 = 1;
const ERROR_NO_DEVICE: i32 = 100;
const ERROR_INVALID_DEVICE: i32 = 101;
const ERROR_NOT_READY: i32 = 600;
const ERROR_PEER_ACCESS_ALREADY_ENABLED: i32 = 704;
const ERROR_NOT_SUPPORTED: i32 = 801;

struct CudaDriver {
    cu_device_get_count: unsafe extern "C" fn(*mut i32) -> i32,
    cu_device_get: unsafe extern "C" fn(*mut i32, i32) -> i32,
    cu_device_get_attribute: unsafe extern "C" fn(*mut i32, i32, i32) -> i32,
    cu_device_primary_ctx_retain: unsafe extern "C" fn(*mut *mut c_void, i32) -> i32,
    cu_ctx_set_current: unsafe extern "C" fn(*mut c_void) -> i32,
    cu_ctx_get_current: unsafe extern "C" fn(*mut *mut c_void) -> i32,
    cu_ctx_push_current: unsafe extern "C" fn(*mut c_void) -> i32,
    cu_ctx_pop_current: unsafe extern "C" fn(*mut *mut c_void) -> i32,
    cu_ctx_get_device: unsafe extern "C" fn(*mut i32) -> i32,
    cu_stream_get_ctx: unsafe extern "C" fn(*mut c_void, *mut *mut c_void) -> i32,
    cu_mem_alloc: unsafe extern "C" fn(*mut u64, usize) -> i32,
    cu_mem_free: unsafe extern "C" fn(u64) -> i32,
    cu_memset_d8: unsafe extern "C" fn(u64, u8, usize) -> i32,
    cu_mem_host_alloc: unsafe extern "C" fn(*mut *mut c_void, usize, u32) -> i32,
    cu_mem_free_host: unsafe extern "C" fn(*mut c_void) -> i32,
    cu_mem_host_register: unsafe extern "C" fn(*mut c_void, usize, u32) -> i32,
    cu_mem_host_unregister: unsafe extern "C" fn(*mut c_void) -> i32,
    cu_stream_create: unsafe extern "C" fn(*mut *mut c_void, u32) -> i32,
    cu_stream_destroy: unsafe extern "C" fn(*mut c_void) -> i32,
    cu_event_create: unsafe extern "C" fn(*mut *mut c_void, u32) -> i32,
    cu_event_destroy: unsafe extern "C" fn(*mut c_void) -> i32,
    cu_memcpy_async: unsafe extern "C" fn(u64, u64, usize, *mut c_void) -> i32,
    cu_event_record: unsafe extern "C" fn(*mut c_void, *mut c_void) -> i32,
    cu_stream_wait_event: unsafe extern "C" fn(*mut c_void, *mut c_void, u32) -> i32,
    cu_event_query: unsafe extern "C" fn(*mut c_void) -> i32,
    cu_stream_synchronize: unsafe extern "C" fn(*mut c_void) -> i32,
    cu_flush_gdr_writes: Option<unsafe extern "C" fn(i32, i32) -> i32>,
    cu_device_can_access_peer: unsafe extern "C" fn(*mut i32, i32, i32) -> i32,
    cu_ctx_enable_peer_access: unsafe extern "C" fn(*mut c_void, u32) -> i32,
    cu_pointer_get_attribute: unsafe extern "C" fn(*mut c_void, i32, u64) -> i32,
    cu_pointer_set_attribute: unsafe extern "C" fn(*const c_void, i32, u64) -> i32,
}

static CUDA_DRIVER: OnceLock<Result<CudaDriver, i32>> = OnceLock::new();
static PRIMARY_CTXS: OnceLock<Mutex<BTreeMap<u32, RawCtxGuard>>> = OnceLock::new();

unsafe fn load_sym<T: Copy>(handle: *mut c_void, name: &'static [u8]) -> Result<T, i32> {
    let ptr = unsafe { dlsym(handle, name.as_ptr().cast()) };
    if ptr.is_null() {
        return Err(ERROR_NOT_SUPPORTED);
    }
    Ok(unsafe { std::mem::transmute_copy(&ptr) })
}

unsafe fn try_load_sym<T: Copy>(handle: *mut c_void, name: &'static [u8]) -> Option<T> {
    let ptr = unsafe { dlsym(handle, name.as_ptr().cast()) };
    if ptr.is_null() {
        None
    } else {
        Some(unsafe { std::mem::transmute_copy(&ptr) })
    }
}

fn load_driver() -> Result<CudaDriver, i32> {
    let mut handle = unsafe { dlopen(b"libcuda.so.1\0".as_ptr().cast(), RTLD_LAZY | RTLD_LOCAL) };
    if handle.is_null() {
        handle = unsafe { dlopen(b"libcuda.so\0".as_ptr().cast(), RTLD_LAZY | RTLD_LOCAL) };
    }
    if handle.is_null() {
        return Err(ERROR_NO_DEVICE);
    }
    let cu_init: unsafe extern "C" fn(u32) -> i32 = unsafe { load_sym(handle, b"cuInit\0") }?;
    let init_code = unsafe { cu_init(0) };
    if init_code != 0 {
        return Err(init_code);
    }
    Ok(CudaDriver {
        cu_device_get_count: unsafe { load_sym(handle, b"cuDeviceGetCount\0") }?,
        cu_device_get: unsafe { load_sym(handle, b"cuDeviceGet\0") }?,
        cu_device_get_attribute: unsafe { load_sym(handle, b"cuDeviceGetAttribute\0") }?,
        cu_device_primary_ctx_retain: unsafe { load_sym(handle, b"cuDevicePrimaryCtxRetain\0") }?,
        cu_ctx_set_current: unsafe { load_sym(handle, b"cuCtxSetCurrent\0") }?,
        cu_ctx_get_current: unsafe { load_sym(handle, b"cuCtxGetCurrent\0") }?,
        cu_ctx_push_current: unsafe { load_sym(handle, b"cuCtxPushCurrent_v2\0") }?,
        cu_ctx_pop_current: unsafe { load_sym(handle, b"cuCtxPopCurrent_v2\0") }?,
        cu_ctx_get_device: unsafe { load_sym(handle, b"cuCtxGetDevice\0") }?,
        cu_stream_get_ctx: unsafe { load_sym(handle, b"cuStreamGetCtx\0") }?,
        cu_mem_alloc: unsafe { load_sym(handle, b"cuMemAlloc_v2\0") }?,
        cu_mem_free: unsafe { load_sym(handle, b"cuMemFree_v2\0") }?,
        cu_memset_d8: unsafe { load_sym(handle, b"cuMemsetD8_v2\0") }?,
        cu_mem_host_alloc: unsafe { load_sym(handle, b"cuMemHostAlloc\0") }?,
        cu_mem_free_host: unsafe { load_sym(handle, b"cuMemFreeHost\0") }?,
        cu_mem_host_register: unsafe { load_sym(handle, b"cuMemHostRegister_v2\0") }?,
        cu_mem_host_unregister: unsafe { load_sym(handle, b"cuMemHostUnregister\0") }?,
        cu_stream_create: unsafe { load_sym(handle, b"cuStreamCreate\0") }?,
        cu_stream_destroy: unsafe { load_sym(handle, b"cuStreamDestroy_v2\0") }?,
        cu_event_create: unsafe { load_sym(handle, b"cuEventCreate\0") }?,
        cu_event_destroy: unsafe { load_sym(handle, b"cuEventDestroy_v2\0") }?,
        cu_memcpy_async: unsafe { load_sym(handle, b"cuMemcpyAsync\0") }?,
        cu_event_record: unsafe { load_sym(handle, b"cuEventRecord\0") }?,
        cu_stream_wait_event: unsafe { load_sym(handle, b"cuStreamWaitEvent\0") }?,
        cu_event_query: unsafe { load_sym(handle, b"cuEventQuery\0") }?,
        cu_stream_synchronize: unsafe { load_sym(handle, b"cuStreamSynchronize\0") }?,
        cu_flush_gdr_writes: unsafe { try_load_sym(handle, b"cuFlushGPUDirectRDMAWrites\0") },
        cu_device_can_access_peer: unsafe { load_sym(handle, b"cuDeviceCanAccessPeer\0") }?,
        cu_ctx_enable_peer_access: unsafe { load_sym(handle, b"cuCtxEnablePeerAccess\0") }?,
        cu_pointer_get_attribute: unsafe { load_sym(handle, b"cuPointerGetAttribute\0") }?,
        cu_pointer_set_attribute: unsafe { load_sym(handle, b"cuPointerSetAttribute\0") }?,
    })
}

fn driver() -> Result<&'static CudaDriver, CudaError> {
    match CUDA_DRIVER.get_or_init(load_driver) {
        Ok(drv) => Ok(drv),
        Err(code) => Err(CudaError(*code)),
    }
}

struct RawCtxInner {
    ctx: *mut c_void,
    device: DeviceId,
}

// SAFETY: A CUDA `CUcontext` handle can be pushed/popped across host threads
// via `cuCtxPushCurrent_v2`/`cuCtxPopCurrent_v2`.
unsafe impl Send for RawCtxInner {}

// SAFETY: Sharing an immutable `CUcontext` handle across threads is thread-safe
// in the CUDA Driver API; per-thread context stack updates use push/pop.
unsafe impl Sync for RawCtxInner {}

#[derive(Clone)]
pub(super) struct RawCtxGuard(Arc<RawCtxInner>);

impl RawCtxGuard {
    fn from_raw(ctx: *mut c_void, device: DeviceId) -> Self {
        Self(Arc::new(RawCtxInner { ctx, device }))
    }

    fn as_ptr(&self) -> *mut c_void {
        self.0.ctx
    }

    #[allow(dead_code)]
    fn device(&self) -> DeviceId {
        self.0.device
    }
}

struct CtxPushGuard<'a> {
    drv: &'a CudaDriver,
    pushed: bool,
}

impl<'a> CtxPushGuard<'a> {
    fn push(drv: &'a CudaDriver, ctx: *mut c_void) -> Result<Self, CudaError> {
        let code = unsafe { (drv.cu_ctx_push_current)(ctx) };
        if code != 0 {
            return Err(CudaError(code));
        }
        Ok(Self { drv, pushed: true })
    }

    fn push_guard(drv: &'a CudaDriver, guard: &RawCtxGuard) -> Result<Self, CudaError> {
        Self::push(drv, guard.as_ptr())
    }
}

impl Drop for CtxPushGuard<'_> {
    fn drop(&mut self) {
        if self.pushed {
            let mut popped: *mut c_void = ptr::null_mut();
            let _ = unsafe { (self.drv.cu_ctx_pop_current)(&mut popped) };
            self.pushed = false;
        }
    }
}

fn retain_primary_ctx(drv: &CudaDriver, device: DeviceId) -> Result<RawCtxGuard, CudaError> {
    if device > i32::MAX as u32 {
        return Err(CudaError(ERROR_INVALID_DEVICE));
    }
    let map = PRIMARY_CTXS.get_or_init(|| Mutex::new(BTreeMap::new()));
    let mut guard = map.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(existing) = guard.get(&device) {
        return Ok(existing.clone());
    }
    let mut cu_dev: i32 = 0;
    let code = unsafe { (drv.cu_device_get)(&mut cu_dev, device as i32) };
    if code != 0 {
        return Err(CudaError(code));
    }
    let mut ctx: *mut c_void = ptr::null_mut();
    let code = unsafe { (drv.cu_device_primary_ctx_retain)(&mut ctx, cu_dev) };
    if code != 0 {
        return Err(CudaError(code));
    }
    let ctx_guard = RawCtxGuard::from_raw(ctx, device);
    guard.insert(device, ctx_guard.clone());
    Ok(ctx_guard)
}

fn ensure_current_ctx_guard() -> Result<(&'static CudaDriver, RawCtxGuard), CudaError> {
    let drv = driver()?;
    let mut cur: *mut c_void = ptr::null_mut();
    let code = unsafe { (drv.cu_ctx_get_current)(&mut cur) };
    if code != 0 {
        return Err(CudaError(code));
    }
    if cur.is_null() {
        let ctx_guard = retain_primary_ctx(drv, 0)?;
        let code = unsafe { (drv.cu_ctx_set_current)(ctx_guard.as_ptr()) };
        if code != 0 {
            return Err(CudaError(code));
        }
        Ok((drv, ctx_guard))
    } else {
        let mut cu_dev: i32 = 0;
        let code = unsafe { (drv.cu_ctx_get_device)(&mut cu_dev) };
        let dev = if code == 0 && cu_dev >= 0 {
            cu_dev as u32
        } else {
            0
        };
        Ok((drv, RawCtxGuard::from_raw(cur, dev)))
    }
}

fn push_device_ctx(
    device: DeviceId,
) -> Result<(&'static CudaDriver, RawCtxGuard, CtxPushGuard<'static>), CudaError> {
    let drv = driver()?;
    let ctx_guard = retain_primary_ctx(drv, device)?;
    let push = CtxPushGuard::push_guard(drv, &ctx_guard)?;
    Ok((drv, ctx_guard, push))
}

fn enable_peer_access(
    drv: &CudaDriver,
    stream_ctx: &RawCtxGuard,
    device: DeviceId,
    peer: DeviceId,
) -> Result<(), CudaError> {
    if device > i32::MAX as u32 || peer > i32::MAX as u32 {
        return Err(CudaError(ERROR_INVALID_DEVICE));
    }
    let mut cu_dev = 0;
    let mut cu_peer = 0;
    let c1 = unsafe { (drv.cu_device_get)(&mut cu_dev, device as i32) };
    if c1 != 0 {
        return Err(CudaError(c1));
    }
    let c2 = unsafe { (drv.cu_device_get)(&mut cu_peer, peer as i32) };
    if c2 != 0 {
        return Err(CudaError(c2));
    }
    let mut accessible = 0;
    let c3 = unsafe { (drv.cu_device_can_access_peer)(&mut accessible, cu_dev, cu_peer) };
    if c3 != 0 {
        return Err(CudaError(c3));
    }
    if accessible != 0 {
        let _push = CtxPushGuard::push_guard(drv, stream_ctx)?;
        let peer_ctx = retain_primary_ctx(drv, peer)?;
        let code = unsafe { (drv.cu_ctx_enable_peer_access)(peer_ctx.as_ptr(), 0) };
        if code != 0 && code != ERROR_PEER_ACCESS_ALREADY_ENABLED {
            return Err(CudaError(code));
        }
    }
    Ok(())
}

struct RawDeviceMemInner {
    dptr: AtomicU64,
    ctx: RawCtxGuard,
    owned: bool,
    keep_alive: Option<Arc<dyn Any + Send + Sync>>,
}

// SAFETY: `RawDeviceMemInner` owns a CUDA device pointer (`owned == true`) or
// retains an `Arc` keep-alive for an external slab; moving across threads does
// not dereference device memory, and teardown pushes/pops the owning context.
unsafe impl Send for RawDeviceMemInner {}

// SAFETY: Sharing `&RawDeviceMemInner` across threads exposes only immutable
// metadata and atomic pointer state; access remains gated by linear slot tokens.
unsafe impl Sync for RawDeviceMemInner {}

impl Drop for RawDeviceMemInner {
    fn drop(&mut self) {
        if self.owned {
            let dptr = self.dptr.swap(0, Ordering::AcqRel);
            if dptr != 0 {
                if let Ok(drv) = driver() {
                    if let Ok(_push) = CtxPushGuard::push_guard(drv, &self.ctx) {
                        let _ = unsafe { (drv.cu_mem_free)(dptr) };
                    }
                }
            }
        }
        // `self.keep_alive` drops here after `cuMemFree` / child drops complete.
    }
}

struct RawPinnedHostInner {
    ptr: AtomicUsize,
    ctx: RawCtxGuard,
}

// SAFETY: `RawPinnedHostInner` owns a page-locked CUDA host allocation and
// tears it down under a context push/pop guard when the last `Arc` drops.
unsafe impl Send for RawPinnedHostInner {}

// SAFETY: Sharing `&RawPinnedHostInner` across threads exposes only atomic
// handle state and immutable context metadata; byte access is capability-gated.
unsafe impl Sync for RawPinnedHostInner {}

impl Drop for RawPinnedHostInner {
    fn drop(&mut self) {
        let ptr = self.ptr.swap(0, Ordering::AcqRel);
        if ptr != 0 {
            if let Ok(drv) = driver() {
                if let Ok(_push) = CtxPushGuard::push_guard(drv, &self.ctx) {
                    let _ = unsafe { (drv.cu_mem_free_host)(ptr::without_provenance_mut(ptr)) };
                }
            }
        }
    }
}

struct RawHostRegInner {
    ptr: AtomicUsize,
    ctx: RawCtxGuard,
    owned: bool,
    keep_alive: Option<DmaKeepAlive>,
}

// SAFETY: `RawHostRegInner` owns a `cuMemHostRegister` registration (when `owned`)
// or borrows caller-pinned host memory, retaining `keep_alive` until after
// `cuMemHostUnregister` (if owned) completes.
unsafe impl Send for RawHostRegInner {}

// SAFETY: Sharing `&RawHostRegInner` across threads only exposes immutable
// registration metadata and atomic unregister state.
unsafe impl Sync for RawHostRegInner {}

impl Drop for RawHostRegInner {
    fn drop(&mut self) {
        let ptr = self.ptr.swap(0, Ordering::AcqRel);
        if self.owned && ptr != 0 {
            if let Ok(drv) = driver() {
                if let Ok(_push) = CtxPushGuard::push_guard(drv, &self.ctx) {
                    let _ =
                        unsafe { (drv.cu_mem_host_unregister)(ptr::without_provenance_mut(ptr)) };
                }
            }
        }
        // `self.keep_alive` drops here AFTER `cuMemHostUnregister` (when owned).
    }
}

struct RawStreamInner {
    raw: AtomicUsize,
    ctx: RawCtxGuard,
    owned: bool,
}

// SAFETY: CUDA streams are thread-safe handles across host threads when paired
// with their owning `CUcontext` push/pop guard.
unsafe impl Send for RawStreamInner {}

// SAFETY: Enqueueing operations on a CUDA stream is driver-synchronized and safe
// across threads; `Drop` destroys owned streams once the final `Arc` drops.
unsafe impl Sync for RawStreamInner {}

impl Drop for RawStreamInner {
    fn drop(&mut self) {
        if self.owned {
            let raw = self.raw.swap(0, Ordering::AcqRel);
            if raw != 0 {
                if let Ok(drv) = driver() {
                    if let Ok(_push) = CtxPushGuard::push_guard(drv, &self.ctx) {
                        let _ =
                            unsafe { (drv.cu_stream_destroy)(ptr::without_provenance_mut(raw)) };
                    }
                }
            }
        }
    }
}

struct RawEventInner {
    raw: AtomicUsize,
    ctx: RawCtxGuard,
}

// SAFETY: CUDA events are thread-safe handles across host threads when paired
// with their owning `CUcontext` push/pop guard.
unsafe impl Send for RawEventInner {}

// SAFETY: Querying and recording CUDA events across threads is safe in the CUDA
// driver; `Drop` destroys the event once the final `Arc` drops.
unsafe impl Sync for RawEventInner {}

impl Drop for RawEventInner {
    fn drop(&mut self) {
        let raw = self.raw.swap(0, Ordering::AcqRel);
        if raw != 0 {
            if let Ok(drv) = driver() {
                if let Ok(_push) = CtxPushGuard::push_guard(drv, &self.ctx) {
                    let _ = unsafe { (drv.cu_event_destroy)(ptr::without_provenance_mut(raw)) };
                }
            }
        }
    }
}

impl fmt::Debug for ExternalDeviceSlab {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ExternalDeviceSlab")
            .field("base_ptr", &self.base_ptr)
            .field("byte_len", &self.byte_len)
            .field("has_keep_alive", &self.keep_alive.is_some())
            .finish()
    }
}

verus! {

/// Externally owned CUDA stream handle (`CUstream` cast to `usize`) registered
/// without transferring destroy ownership.
#[verifier::external_body]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ExternalStream(pub NonZeroUsize);

impl ExternalStream {
    #[verifier::external_body]
    pub const fn new(raw: NonZeroUsize) -> Self {
        Self(raw)
    }

    #[verifier::external_body]
    pub const fn get(&self) -> NonZeroUsize {
        self.0
    }

    #[verifier::external_body]
    pub const fn as_usize(&self) -> usize {
        self.0.get()
    }
}

/// Soundly adopted external GPU device slab (e.g., fixed-address CUDA VMM state pool).
#[verifier::external_body]
pub struct ExternalDeviceSlab {
    base_ptr: DeviceAddr,
    byte_len: usize,
    keep_alive: Option<Arc<dyn Any + Send + Sync>>,
}

impl ExternalDeviceSlab {
    pub uninterp spec fn base_addr_spec(&self) -> u64;

    pub uninterp spec fn byte_len_spec(&self) -> usize;

    pub closed spec fn well_formed(&self) -> bool {
        &&& self.base_addr_spec() != 0
        &&& self.byte_len_spec() > 0
        &&& self.base_addr_spec() + (self.byte_len_spec() as nat) <= u64::MAX
        &&& (self.base_addr_spec() as usize) + self.byte_len_spec() <= usize::MAX
    }

    #[verifier::external_body]
    pub fn base_ptr(&self) -> (r: DeviceAddr)
        ensures
            r.addr_spec() == self.base_addr_spec(),
            self.well_formed() ==> r.addr_spec() != 0,
    {
        self.base_ptr
    }

    #[verifier::external_body]
    pub fn byte_len(&self) -> (r: usize)
        ensures
            r == self.byte_len_spec(),
    {
        self.byte_len
    }

    #[verifier::external_body]
    pub fn has_keep_alive(&self) -> bool {
        self.keep_alive.is_some()
    }
}

#[verifier::external_body]
pub(super) struct RawDeviceMemGuard(Arc<RawDeviceMemInner>);

#[verifier::external_body]
pub(super) struct RawPinnedHostGuard(Arc<RawPinnedHostInner>);

#[verifier::external_body]
pub(super) struct RawStreamGuard(Arc<RawStreamInner>);

impl RawStreamGuard {
    #[verifier::external_body]
    pub(super) fn is_owned(&self) -> bool {
        self.0.owned
    }

    #[verifier::external_body]
    pub(super) fn as_ptr(&self) -> *mut u8 {
        ptr::without_provenance_mut(self.0.raw.load(Ordering::Acquire))
    }

    #[verifier::external_body]
    pub(super) fn as_raw_addr(&self) -> usize {
        self.0.raw.load(Ordering::Acquire)
    }

    #[verifier::external_body]
    fn disarm(&self) {
        self.0.raw.store(0, Ordering::Release);
    }
}

#[verifier::external_body]
pub(super) struct RawEventGuard(Arc<RawEventInner>);

impl RawEventGuard {
    #[verifier::external_body]
    pub(super) fn as_ptr(&self) -> *mut u8 {
        ptr::without_provenance_mut(self.0.raw.load(Ordering::Acquire))
    }

    #[verifier::external_body]
    pub(super) fn as_raw_addr(&self) -> usize {
        self.0.raw.load(Ordering::Acquire)
    }

    #[verifier::external_body]
    fn disarm(&self) {
        self.0.raw.store(0, Ordering::Release);
    }
}

#[verifier::external_body]
pub(super) struct RawHostRegGuard(Arc<RawHostRegInner>);

impl RawHostRegGuard {
    #[verifier::external_body]
    pub(super) fn slot_ptr(&self, addr: usize, offset: usize) -> (r: *mut u8)
        requires
            addr + offset <= usize::MAX,
        ensures
            r.addr() == addr + offset,
    {
        let _ = addr;
        ptr::without_provenance_mut(self.0.ptr.load(Ordering::Acquire).saturating_add(offset))
    }

    #[verifier::external_body]
    pub(super) fn as_ptr(&self) -> *mut u8 {
        ptr::without_provenance_mut(self.0.ptr.load(Ordering::Acquire))
    }

    #[verifier::external_body]
    fn disarm(&self) {
        self.0.ptr.store(0, Ordering::Release);
    }
}

fn status(code: i32) -> (r: Result<(), CudaError>)
    ensures
        r.is_ok() == (code == 0),
{
    if code == 0 {
        Ok(())
    } else {
        Err(CudaError(code))
    }
}

#[verifier::external_body]
pub(super) fn raw_device_count() -> Result<u32, CudaError> {
    let drv = driver()?;
    let mut count = 0;
    status(unsafe { (drv.cu_device_get_count)(&mut count) })?;
    Ok(count as u32)
}

#[verifier::external_body]
pub(super) fn raw_gdr_writes_ordering(device: i32) -> Result<GdrWritesOrdering, CudaError> {
    let drv = driver()?;
    let mut cu_dev = 0;
    status(unsafe { (drv.cu_device_get)(&mut cu_dev, device) })?;
    let mut val = 0;
    status(
        unsafe { (drv.cu_device_get_attribute)(&mut val, DEV_ATTR_GDR_WRITES_ORDERING, cu_dev) },
    )?;
    Ok(
        if val >= 200 {
            GdrWritesOrdering::AllDevices
        } else if val >= 100 {
            GdrWritesOrdering::Owner
        } else {
            GdrWritesOrdering::None
        },
    )
}

#[verifier::external_body]
pub(super) fn raw_gdr_flush_writes_supported(device: i32) -> Result<bool, CudaError> {
    let drv = driver()?;
    let mut cu_dev = 0;
    status(unsafe { (drv.cu_device_get)(&mut cu_dev, device) })?;
    let mut val = 0;
    status(
        unsafe { (drv.cu_device_get_attribute)(&mut val, DEV_ATTR_GDR_FLUSH_WRITES_OPTIONS, cu_dev)
        },
    )?;
    Ok((val & GDR_FLUSH_WRITES_OPTION_HOST) != 0)
}

#[verifier::external_body]
pub(super) fn raw_flush_gdr_writes(device: i32) -> Result<(), CudaError> {
    if device < 0 {
        return Err(CudaError(ERROR_INVALID_DEVICE));
    }
    let (drv, _ctx, _push) = push_device_ctx(device as DeviceId)?;
    let Some(flush_fn) = drv.cu_flush_gdr_writes else {
        return Err(CudaError(ERROR_NOT_SUPPORTED));
    };
    status(unsafe { flush_fn(GDR_FLUSH_TARGET_CURRENT_CTX, GDR_FLUSH_SCOPE_TO_OWNER) })
}

/// Enable synchronous CUDA visibility for peer-memory access to this allocation.
#[allow(dead_code)]
#[verifier::external_body]
pub(super) fn raw_enable_sync_memops(buf: &CudaBuffer) -> Result<(), CudaError>
    requires
        buf.well_formed(),
{
    let CudaPointerKind::Device(device) = buf.memory.kind else { unreachable!() };
    let (drv, _ctx, _push) = push_device_ctx(device)?;
    let sync_val: u32 = 1;
    status(
        unsafe {
            (drv.cu_pointer_set_attribute)(
                (&sync_val as *const u32).cast(),
                CU_POINTER_ATTRIBUTE_SYNC_MEMOPS,
                buf.memory.allocation.raw_parts().0.addr() as u64,
            )
        },
    )
}

/// Coverage: a fresh live device allocation on the selected GPU, zero-initialized.
#[verifier::external_body]
pub(super) fn raw_alloc_device(device: DeviceId, len: usize) -> (r: Result<
    (DmaAllocation, RawDeviceMemGuard),
    CudaError,
>)
    ensures
        r matches Ok((a, _)) ==> a.well_formed() && a.total_len() == len && a.device_spec() == Some(
            device,
        ),
{
    let (drv, ctx, _push) = push_device_ctx(device)?;
    let mut dptr: u64 = 0;
    let alloc_len = len.max(1);
    status(unsafe { (drv.cu_mem_alloc)(&mut dptr, alloc_len) })?;
    if let Err(e) = status(unsafe { (drv.cu_memset_d8)(dptr, 0, alloc_len) }) {
        let _ = unsafe { (drv.cu_mem_free)(dptr) };
        return Err(e);
    }
    let ptr = ptr::without_provenance_mut::<u8>(dptr as usize);
    let inner = Arc::new(
        RawDeviceMemInner { dptr: AtomicU64::new(dptr), ctx, owned: true, keep_alive: None },
    );
    let keep_alive = DmaKeepAlive::from_arc(Arc::clone(&inner) as Arc<dyn Any + Send + Sync>);
    let alloc = unsafe {
        DmaAllocation::from_live_allocation_with_keep_alive(
            ptr,
            len,
            Some(device),
            Some(keep_alive),
        )
    };
    Ok((alloc, RawDeviceMemGuard(inner)))
}

/// Coverage: adopt an externally allocated, permanently mapped device slab on `device`.
/// The caller retains ownership of the underlying device memory (`owned = false`).
#[verifier::external_body]
pub(super) fn raw_adopt_device_slab(
    device: DeviceId,
    base_ptr: usize,
    len: usize,
    keep_alive: Option<DmaKeepAlive>,
) -> (r: Result<(DmaAllocation, RawDeviceMemGuard), CudaError>)
    requires
        base_ptr != 0,
        len > 0,
        base_ptr + len <= usize::MAX,
    ensures
        r matches Ok((a, _)) ==> a.well_formed() && a.total_len() == len && a.address() == base_ptr
            && a.device_spec() == Some(device),
{
    if base_ptr == 0 || len == 0 || base_ptr.checked_add(len).is_none() {
        return Err(CudaError::INVALID_VALUE);
    }
    let (_drv, ctx, _push) = push_device_ctx(device)?;
    let ptr = ptr::without_provenance_mut::<u8>(base_ptr);
    let inner = Arc::new(
        RawDeviceMemInner {
            dptr: AtomicU64::new(base_ptr as u64),
            ctx,
            owned: false,
            keep_alive: keep_alive.map(DmaKeepAlive::into_arc),
        },
    );
    let dma_keep_alive = DmaKeepAlive::from_arc(Arc::clone(&inner) as Arc<dyn Any + Send + Sync>);
    let alloc = unsafe {
        DmaAllocation::from_live_allocation_with_keep_alive(
            ptr,
            len,
            Some(device),
            Some(dma_keep_alive),
        )
    };
    Ok((alloc, RawDeviceMemGuard(inner)))
}

/// Adopt an `ExternalDeviceSlab` covering `len <= slab.byte_len()` bytes on `device`.
#[verifier::external_body]
pub(super) fn raw_adopt_external_device_slab(
    device: DeviceId,
    slab: ExternalDeviceSlab,
    len: usize,
) -> (r: Result<(DmaAllocation, RawDeviceMemGuard), CudaError>)
    requires
        slab.well_formed(),
        len > 0,
        len <= slab.byte_len_spec(),
    ensures
        r matches Ok((a, _)) ==> a.well_formed() && a.total_len() == len && a.address()
            == slab.base_addr_spec() as usize && a.device_spec() == Some(device),
{
    let base = slab.base_ptr.get() as usize;
    if len == 0 || len > slab.byte_len || base == 0 || base.checked_add(len).is_none() {
        return Err(CudaError::INVALID_VALUE);
    }
    raw_adopt_device_slab(device, base, len, slab.keep_alive.map(DmaKeepAlive::from_arc))
}

/// Coverage: a fresh page-locked allocation, initialized for CPU byte reads.
#[verifier::external_body]
pub(super) fn raw_alloc_host(len: usize) -> (r: Result<
    (DmaAllocation, RawPinnedHostGuard),
    CudaError,
>)
    ensures
        r matches Ok((a, _)) ==> a.well_formed() && a.total_len() == len
            && a.device_spec().is_none(),
{
    let (drv, ctx) = ensure_current_ctx_guard()?;
    let mut ptr = ptr::null_mut();
    status(unsafe { (drv.cu_mem_host_alloc)(&mut ptr, len.max(1), 0) })?;
    unsafe {
        ptr.cast::<u8>().write_bytes(0, len);
    }
    let inner = Arc::new(RawPinnedHostInner { ptr: AtomicUsize::new(ptr.addr()), ctx });
    let keep_alive = DmaKeepAlive::from_arc(Arc::clone(&inner) as Arc<dyn Any + Send + Sync>);
    let alloc = unsafe {
        DmaAllocation::from_live_allocation_with_keep_alive(ptr.cast(), len, None, Some(keep_alive))
    };
    Ok((alloc, RawPinnedHostGuard(inner)))
}

/// Coverage: pin the existing CPU byte range in place, retaining `keep_alive`
/// until after `cuMemHostUnregister`.
#[verifier::external_body]
pub(super) fn raw_host_register(
    ptr: *mut u8,
    len: usize,
    keep_alive: Option<DmaKeepAlive>,
) -> Result<RawHostRegGuard, CudaError>
    requires
        ptr.addr() + len <= usize::MAX,
{
    if ptr.is_null() || len == 0 {
        return Err(CudaError::INVALID_VALUE);
    }
    let (drv, ctx) = ensure_current_ctx_guard()?;
    status(unsafe { (drv.cu_mem_host_register)(ptr.cast(), len, HOST_REGISTER_PORTABLE) })?;
    Ok(RawHostRegGuard::new(ptr, ctx, keep_alive))
}

/// Coverage: adopt a caller-owned CUDA page-locked host range (`cuMemHostAlloc`
/// or previously `cuMemHostRegister`ed) without re-registering or unregistering on drop.
#[verifier::external_body]
pub(super) fn raw_host_adopt_pinned(
    ptr: *mut u8,
    len: usize,
    keep_alive: Option<DmaKeepAlive>,
) -> Result<RawHostRegGuard, CudaError>
    requires
        ptr.addr() + len <= usize::MAX,
{
    if ptr.is_null() || len == 0 {
        return Err(CudaError::INVALID_VALUE);
    }
    let end_addr = ptr.addr().checked_add(len - 1).ok_or(CudaError::INVALID_VALUE)?;
    let (drv, ctx) = ensure_current_ctx_guard()?;
    let mut start_type: u32 = 0;
    status(
        unsafe {
            (drv.cu_pointer_get_attribute)(
                (&mut start_type as *mut u32).cast(),
                CU_POINTER_ATTRIBUTE_MEMORY_TYPE,
                ptr.addr() as u64,
            )
        },
    )?;
    if start_type != CU_MEMORYTYPE_HOST {
        return Err(CudaError::INVALID_VALUE);
    }
    if end_addr != ptr.addr() {
        let mut end_type: u32 = 0;
        status(
            unsafe {
                (drv.cu_pointer_get_attribute)(
                    (&mut end_type as *mut u32).cast(),
                    CU_POINTER_ATTRIBUTE_MEMORY_TYPE,
                    end_addr as u64,
                )
            },
        )?;
        if end_type != CU_MEMORYTYPE_HOST {
            return Err(CudaError::INVALID_VALUE);
        }
    }
    Ok(RawHostRegGuard::new_borrowed(ptr, ctx, keep_alive))
}

/// Precedence: non-blocking FIFO, independent of the legacy default stream.
#[verifier::external_body]
pub(super) fn raw_stream_create(device: DeviceId) -> Result<RawStreamGuard, CudaError> {
    let (drv, ctx, _push) = push_device_ctx(device)?;
    let mut stream = ptr::null_mut();
    status(unsafe { (drv.cu_stream_create)(&mut stream, STREAM_NON_BLOCKING) })?;
    Ok(RawStreamGuard::new(stream.cast(), ctx))
}

/// Adopt a caller-owned non-null `CUstream` on `device` without taking destroy ownership.
/// Validates that the stream is non-null, belongs to a valid `CUcontext`, and targets `device`.
#[verifier::external_body]
pub(super) fn raw_stream_adopt(device: DeviceId, raw_stream: usize) -> Result<
    RawStreamGuard,
    CudaError,
> {
    if raw_stream == 0 {
        return Err(CudaError::INVALID_VALUE);
    }
    let (drv, dev_ctx, _push) = push_device_ctx(device)?;
    let mut cu_dev: i32 = 0;
    status(unsafe { (drv.cu_device_get)(&mut cu_dev, device as i32) })?;
    let mut stream_ctx: *mut c_void = ptr::null_mut();
    status(
        unsafe { (drv.cu_stream_get_ctx)(ptr::without_provenance_mut(raw_stream), &mut stream_ctx)
        },
    )?;
    if stream_ctx.is_null() {
        return Err(CudaError::INVALID_VALUE);
    }
    if stream_ctx != dev_ctx.as_ptr() {
        let _stream_push = CtxPushGuard::push(drv, stream_ctx)?;
        let mut stream_cu_dev: i32 = -1;
        status(unsafe { (drv.cu_ctx_get_device)(&mut stream_cu_dev) })?;
        if stream_cu_dev != cu_dev {
            return Err(CudaError::INVALID_VALUE);
        }
    }
    Ok(
        RawStreamGuard::new_borrowed(
            ptr::without_provenance_mut(raw_stream),
            RawCtxGuard::from_raw(stream_ctx, device),
        ),
    )
}

#[verifier::external_body]
pub(super) fn raw_event_create(device: DeviceId) -> Result<RawEventGuard, CudaError> {
    let (drv, ctx, _push) = push_device_ctx(device)?;
    let mut event = ptr::null_mut();
    status(unsafe { (drv.cu_event_create)(&mut event, EVENT_DISABLE_TIMING) })?;
    Ok(RawEventGuard::new(event.cast(), ctx))
}

#[verifier::external_body]
pub(super) fn raw_stream_destroy(device: DeviceId, guard: RawStreamGuard) -> Result<(), CudaError> {
    if !guard.is_owned() {
        guard.disarm();
        return Ok(());
    }
    let raw = guard.as_ptr();
    if raw.is_null() {
        return Ok(());
    }
    let drv = driver()?;
    let _push = CtxPushGuard::push_guard(drv, &guard.0.ctx)?;
    let _ = device;
    let res = status(unsafe { (drv.cu_stream_destroy)(raw.cast()) });
    if res.is_ok() {
        guard.disarm();
    }
    res
}

#[verifier::external_body]
pub(super) fn raw_event_destroy(device: DeviceId, guard: RawEventGuard) -> Result<(), CudaError> {
    let raw = guard.as_ptr();
    if raw.is_null() {
        return Ok(());
    }
    let drv = driver()?;
    let _push = CtxPushGuard::push_guard(drv, &guard.0.ctx)?;
    let _ = device;
    let res = status(unsafe { (drv.cu_event_destroy)(raw.cast()) });
    if res.is_ok() {
        guard.disarm();
    }
    res
}

/// Precedence: capture exactly the work preceding this record.
#[verifier::external_body]
pub(super) fn raw_event_record(event: &CudaEvent, stream: &CudaStream) -> Result<(), CudaError> {
    let drv = driver()?;
    let _push = CtxPushGuard::push_guard(drv, &stream.raw.0.ctx)?;
    status(unsafe { (drv.cu_event_record)(event.raw.as_ptr().cast(), stream.raw.as_ptr().cast()) })
}

/// Precedence: order future stream work after the recording current at this call.
#[verifier::external_body]
pub(super) fn raw_stream_wait_event(stream: &CudaStream, event: &CudaEvent) -> Result<
    (),
    CudaError,
> {
    let drv = driver()?;
    let _push = CtxPushGuard::push_guard(drv, &stream.raw.0.ctx)?;
    status(
        unsafe {
            (drv.cu_stream_wait_event)(stream.raw.as_ptr().cast(), event.raw.as_ptr().cast(), 0)
        },
    )
}

/// Observation: only success establishes host visibility of the recorded work.
#[verifier::external_body]
pub(super) fn raw_event_query(event: &CudaEvent) -> (r: Result<
    Option<Tracked<ObservedEvents>>,
    CudaError,
>)
    requires
        event.well_formed(),
    ensures
        r matches Ok(Some(evidence)) ==> evidence@.observed(
            event.infos().instance_id(),
            event.observer(),
            event.recorded(),
        ),
{
    let drv = driver()?;
    let _push = CtxPushGuard::push_guard(drv, &event.raw.0.ctx)?;
    match unsafe { (drv.cu_event_query)(event.raw.as_ptr().cast()) } {
        0 => Ok(
            Some(
                unsafe {
                    ObservedEvents::from_completion(
                        Ghost(event.infos().instance_id()),
                        Ghost(event.observer()),
                        Ghost(event.recorded()),
                        Ghost(ISet::empty()),
                    )
                },
            ),
        ),
        ERROR_NOT_READY => Ok(None),
        code => Err(CudaError(code)),
    }
}

/// Observation: success establishes host visibility of all preceding stream work.
#[verifier::external_body]
pub(super) fn raw_stream_synchronize(stream: &CudaStream) -> (r: Result<
    Tracked<ObservedEvents>,
    CudaError,
>)
    requires
        stream.well_formed(),
    ensures
        r matches Ok(evidence) ==> evidence@.observed(
            stream.source().id(),
            stream.source().node(),
            stream.tail(),
        ),
{
    let drv = driver()?;
    let _push = CtxPushGuard::push_guard(drv, &stream.raw.0.ctx)?;
    status(unsafe { (drv.cu_stream_synchronize)(stream.raw.as_ptr().cast()) })?;
    Ok(
        unsafe {
            ObservedEvents::from_completion(
                Ghost(stream.source().id()),
                Ghost(stream.source().node()),
                Ghost(stream.tail()),
                Ghost(ISet::empty()),
            )
        },
    )
}

/// Coverage, behavior, precedence: enqueue a byte-for-byte copy on this FIFO.
/// This witness describes submission only. Visibility requires a later observation.
#[verifier::external_body]
pub(super) fn raw_memcpy_async(stream: &CudaStream, dst: &CudaSlice, src: &CudaSlice) -> (r: Result<
    Tracked<EnqueuedCopy>,
    CudaError,
>)
    requires
        dst.well_formed(),
        src.well_formed(),
        dst.slot_ref().sub_len == src.slot_ref().sub_len,
        src.slot_ref().loc != dst.slot_ref().loc,
    ensures
        r matches Ok(w) ==> w@.access == copy_access(src.slot_ref(), dst.slot_ref()) && w@.effect
            == copy_effect(src.slot_ref(), dst.slot_ref()),
{
    let drv = driver()?;
    let _push = CtxPushGuard::push_guard(drv, &stream.raw.0.ctx)?;
    if let (CudaPointerKind::Device(a), CudaPointerKind::Device(b)) = (
        src.memory.kind,
        dst.memory.kind,
    ) {
        if a != b {
            enable_peer_access(
                drv,
                &stream.raw.0.ctx,
                stream.device,
                if stream.device == a {
                    b
                } else {
                    a
                },
            )?;
        }
    }
    status(
        unsafe {
            (drv.cu_memcpy_async)(
                dst.memory.ptr.addr() as u64,
                src.memory.ptr.addr() as u64,
                src.memory.len,
                stream.raw.as_ptr().cast(),
            )
        },
    )?;
    Ok(
        Tracked(
            EnqueuedCopy {
                access: copy_access(src.slot_ref(), dst.slot_ref()),
                effect: copy_effect(src.slot_ref(), dst.slot_ref()),
            },
        ),
    )
}

/// Witness an external device write already enqueued on `stream` targeting full slot `dst`.
/// Visibility of the written bytes is established only once a subsequent `event_record` /
/// `event_query` or `stream_synchronize` observes this stream event.
#[verifier::external_body]
pub(super) fn raw_record_external_device_write(stream: &CudaStream, dst: &CudaSlice) -> (r: Result<
    (Tracked<EnqueuedCopy>, Ghost<Seq<u8>>),
    CudaError,
>)
    requires
        stream.well_formed(),
        dst.well_formed(),
        dst.slot_ref().is_full(),
        dst.kind() == CudaPointerKind::Device(stream.device()),
    ensures
        r matches Ok((w, bytes)) ==> w@.access == write_access(dst.slot_ref()) && w@.effect
            == splice_bytes(dst.slot_ref(), bytes@) && bytes@.len() == dst.slot_ref().sub_len,
{
    if dst.memory.kind != CudaPointerKind::Device(stream.device) {
        return Err(CudaError::INVALID_VALUE);
    }
    let ghost bytes: Seq<u8> = arbitrary();
    Ok(
        (
            Tracked(
                EnqueuedCopy {
                    access: write_access(dst.slot_ref()),
                    effect: splice_bytes(dst.slot_ref(), bytes),
                },
            ),
            Ghost(bytes),
        ),
    )
}

/// Synchronous reclamation of an owned device base allocation on success.
#[verifier::external_body]
pub(super) fn raw_free_device(buf: &CudaBuffer) -> (r: Result<Tracked<CompletedAccess>, CudaError>)
    requires
        buf.well_formed(),
        buf.is_owned(),
    ensures
        r matches Ok(w) ==> w@.access() == reclaim_slab_access(
            buf.node(),
            buf.space(),
            buf.num_slots() as nat,
        ) && w@.effect() == havoc_effect(),
{
    if !buf.memory.owned {
        return Err(CudaError::INVALID_VALUE);
    }
    let dptr = buf.guard.0.dptr.load(Ordering::Acquire);
    if dptr == 0 {
        return Err(CudaError::INVALID_VALUE);
    }
    let drv = driver()?;
    let _push = CtxPushGuard::push_guard(drv, &buf.guard.0.ctx)?;
    status(unsafe { (drv.cu_mem_free)(dptr) })?;
    buf.guard.0.dptr.store(0, Ordering::Release);
    Ok(
        unsafe {
            CompletedAccess::from_completed_access(
                Ghost(reclaim_slab_access(buf.node(), buf.space(), buf.num_slots() as nat)),
                Ghost(havoc_effect()),
            )
        },
    )
}

/// Synchronous reclamation of the base host allocation on success.
#[verifier::external_body]
pub(super) fn raw_free_host(buf: &CudaHostBuffer) -> (r: Result<
    Tracked<CompletedAccess>,
    CudaError,
>)
    requires
        buf.well_formed(),
    ensures
        r matches Ok(w) ==> w@.access() == reclaim_slab_access(
            buf.node(),
            buf.space(),
            buf.num_slots() as nat,
        ) && w@.effect() == havoc_effect(),
{
    let raw_ptr = buf.guard.0.ptr.load(Ordering::Acquire);
    if raw_ptr == 0 {
        return Err(CudaError::INVALID_VALUE);
    }
    let drv = driver()?;
    let _push = CtxPushGuard::push_guard(drv, &buf.guard.0.ctx)?;
    status(unsafe { (drv.cu_mem_free_host)(ptr::without_provenance_mut(raw_ptr)) })?;
    buf.guard.0.ptr.store(0, Ordering::Release);
    Ok(
        unsafe {
            CompletedAccess::from_completed_access(
                Ghost(reclaim_slab_access(buf.node(), buf.space(), buf.num_slots() as nat)),
                Ghost(havoc_effect()),
            )
        },
    )
}

/// Synchronous deregistration preserves every slot on success.
#[verifier::external_body]
pub(super) fn raw_host_unregister(buf: &CudaHostRegistration) -> (r: Result<
    Tracked<CompletedAccess>,
    CudaError,
>)
    requires
        buf.well_formed(),
    ensures
        r matches Ok(w) ==> w@.access() == dereg_slab_access(
            buf.node(),
            buf.space(),
            buf.num_slots() as nat,
        ) && w@.effect() == (if buf.num_slots() == 1 {
            identity_effect(buf.slot_loc(0))
        } else {
            identity_effect_slab()
        }),
{
    let raw_ptr = buf.guard.as_ptr();
    if raw_ptr.is_null() {
        return Err(CudaError::INVALID_VALUE);
    }
    let drv = driver()?;
    let _push = CtxPushGuard::push_guard(drv, &buf.guard.0.ctx)?;
    if buf.guard.0.owned {
        status(unsafe { (drv.cu_mem_host_unregister)(raw_ptr.cast()) })?;
    }
    buf.guard.disarm();
    Ok(
        unsafe {
            CompletedAccess::from_completed_access(
                Ghost(dereg_slab_access(buf.node(), buf.space(), buf.num_slots() as nat)),
                Ghost(
                    if buf.num_slots() == 1 {
                        identity_effect(buf.slot_loc(0))
                    } else {
                        identity_effect_slab()
                    },
                ),
            )
        },
    )
}

} // verus!
impl RawStreamGuard {
    fn new(raw: *mut u8, ctx: RawCtxGuard) -> Self {
        Self(Arc::new(RawStreamInner {
            raw: AtomicUsize::new(raw.addr()),
            ctx,
            owned: true,
        }))
    }

    fn new_borrowed(raw: *mut u8, ctx: RawCtxGuard) -> Self {
        Self(Arc::new(RawStreamInner {
            raw: AtomicUsize::new(raw.addr()),
            ctx,
            owned: false,
        }))
    }
}

impl RawEventGuard {
    fn new(raw: *mut u8, ctx: RawCtxGuard) -> Self {
        Self(Arc::new(RawEventInner {
            raw: AtomicUsize::new(raw.addr()),
            ctx,
        }))
    }
}

impl RawHostRegGuard {
    fn new(raw: *mut u8, ctx: RawCtxGuard, keep_alive: Option<DmaKeepAlive>) -> Self {
        Self(Arc::new(RawHostRegInner {
            ptr: AtomicUsize::new(raw.addr()),
            ctx,
            owned: true,
            keep_alive,
        }))
    }

    fn new_borrowed(raw: *mut u8, ctx: RawCtxGuard, keep_alive: Option<DmaKeepAlive>) -> Self {
        Self(Arc::new(RawHostRegInner {
            ptr: AtomicUsize::new(raw.addr()),
            ctx,
            owned: false,
            keep_alive,
        }))
    }
}

impl ExternalStream {
    /// Wrap a non-null `CUstream` pointer as an `ExternalStream`.
    ///
    /// # Safety
    /// `raw` must be a valid non-null `CUstream` handle that outlives its
    /// registration in `CudaStream::adopt_external`.
    pub unsafe fn from_raw_ptr(raw: *mut c_void) -> Result<Self, CudaError> {
        let Some(nz) = NonZeroUsize::new(raw.addr()) else {
            return Err(CudaError::INVALID_VALUE);
        };
        Ok(Self(nz))
    }
}

impl Clone for ExternalDeviceSlab {
    fn clone(&self) -> Self {
        Self {
            base_ptr: self.base_ptr,
            byte_len: self.byte_len,
            keep_alive: self.keep_alive.clone(),
        }
    }
}

impl ExternalDeviceSlab {
    /// Construct an external device slab from a non-zero device address and optional `Arc` owner.
    ///
    /// # Safety
    /// `[base_ptr, base_ptr + byte_len)` must be permanently mapped RW device memory on
    /// the target GPU and remain mapped for the lifetime of `keep_alive` (or until all
    /// referencing buffers/registrations drain and drop if `keep_alive` is `None`).
    pub unsafe fn from_raw_parts(
        base_ptr: DeviceAddr,
        byte_len: usize,
        keep_alive: Option<Arc<dyn Any + Send + Sync>>,
    ) -> Result<Self, CudaError> {
        let raw = base_ptr.get();
        if raw == 0 || byte_len == 0 {
            return Err(CudaError::INVALID_VALUE);
        }
        if base_ptr.checked_add(byte_len as u64).is_none() {
            return Err(CudaError::INVALID_VALUE);
        }
        if (raw as usize).checked_add(byte_len).is_none() {
            return Err(CudaError::INVALID_VALUE);
        }
        Ok(Self {
            base_ptr,
            byte_len,
            keep_alive,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    struct DropFlag(Arc<AtomicUsize>);
    impl Drop for DropFlag {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    #[test]
    fn external_device_slab_and_stream_validate_inputs_on_cpu() {
        fn assert_static_send<T: 'static + Send>() {}
        assert_static_send::<CudaBuffer>();
        assert_static_send::<CudaHostBuffer>();
        assert_static_send::<CudaHostRegistration>();
        assert_static_send::<CudaStream>();
        assert_static_send::<CudaEvent>();
        assert_static_send::<ExternalDeviceSlab>();
        assert_static_send::<ExternalStream>();

        let drops = Arc::new(AtomicUsize::new(0));
        let keep_alive: Arc<dyn Any + Send + Sync> = Arc::new(DropFlag(Arc::clone(&drops)));
        let valid_addr = DeviceAddr::new(0x1000_0000).unwrap();

        assert_eq!(
            unsafe {
                ExternalDeviceSlab::from_raw_parts(valid_addr, 0, Some(Arc::clone(&keep_alive)))
            }
            .err(),
            Some(CudaError::INVALID_VALUE)
        );
        let near_max = DeviceAddr::new(u64::MAX - 4095).unwrap();
        assert_eq!(
            unsafe {
                ExternalDeviceSlab::from_raw_parts(near_max, 8192, Some(Arc::clone(&keep_alive)))
            }
            .err(),
            Some(CudaError::INVALID_VALUE)
        );
        let slab =
            unsafe { ExternalDeviceSlab::from_raw_parts(valid_addr, 4096, Some(keep_alive)) }
                .unwrap();
        assert_eq!(slab.base_ptr(), valid_addr);
        assert_eq!(slab.byte_len(), 4096);
        assert_eq!(drops.load(Ordering::SeqCst), 0);
        drop(slab);
        assert_eq!(drops.load(Ordering::SeqCst), 1);

        assert_eq!(
            unsafe { ExternalStream::from_raw_ptr(ptr::null_mut()) }.err(),
            Some(CudaError::INVALID_VALUE)
        );
    }

    struct TestSlab {
        alloc: DmaAllocation,
    }
    impl HostDmaSlab for TestSlab {
        fn slab_allocation(&self) -> &DmaAllocation {
            &self.alloc
        }
        fn slab_num_slots_exec(&self) -> usize {
            2
        }
        fn slab_slot_len_exec(&self) -> usize {
            4096
        }
    }

    #[test]
    #[ignore = "requires CUDA hardware; run with --ignored"]
    fn external_slabs_and_stream_hardware_lifecycle() {
        let count = raw_device_count().expect("query CUDA device count");
        assert!(count > 0, "requires at least one CUDA device");

        let drops = Arc::new(AtomicUsize::new(0));
        let mut backing = vec![0u8; 8192 + 4096];
        let base = backing.as_mut_ptr().addr();
        let aligned = (base + 4095) & !4095;
        let ptr = ptr::without_provenance_mut::<u8>(aligned);
        let ka = DmaKeepAlive::from_arc(Arc::new((backing, DropFlag(Arc::clone(&drops)))));
        let alloc = unsafe {
            DmaAllocation::from_live_allocation_with_keep_alive(ptr, 8192, None, Some(ka))
        };

        let slab = TestSlab { alloc };

        let reg = host_register(&slab).unwrap();
        // Dropping `slab` early must keep backing memory alive until `reg` unregisters.
        drop(slab);
        assert_eq!(drops.load(Ordering::SeqCst), 0);
        drop(reg);
        assert_eq!(drops.load(Ordering::SeqCst), 1);

        let (owner_dev, _) = alloc_device(Tracked::assume_new(), 0, 8192).unwrap();
        let dev_drops = Arc::new(AtomicUsize::new(0));
        let ext_dev = unsafe {
            ExternalDeviceSlab::from_raw_parts(
                owner_dev.device_addr().unwrap(),
                8192,
                Some(Arc::new(DropFlag(Arc::clone(&dev_drops)))),
            )
        }
        .unwrap();
        let (adopted_dev, _) =
            CudaBuffer::from_external(Tracked::assume_new(), 0, ext_dev, 2, 4096).unwrap();
        assert!(!adopted_dev.is_owned_val());
        drop(adopted_dev);
        assert_eq!(dev_drops.load(Ordering::SeqCst), 1);

        let owner_stream = CudaStream::new(0, Tracked::assume_new()).unwrap();
        let ext_stream =
            unsafe { ExternalStream::from_raw_ptr(owner_stream.raw.as_ptr().cast()) }.unwrap();
        let adopted_stream =
            CudaStream::adopt_external(0, ext_stream, Tracked::assume_new()).unwrap();
        adopted_stream.destroy().unwrap();
        owner_stream.destroy().unwrap();
    }
}
