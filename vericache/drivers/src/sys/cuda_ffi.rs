//! Runtime-loaded CUDA Driver FFI (`dlopen("libcuda.so.1")`, zero build-time CUDA linkage).
use super::bootstrap_ffi::DmaKeepAlive;
use super::host_ffi::HostSlab;
use super::DriverError;
use std::any::Any;
use std::ffi::c_void;
use std::fmt;
use std::num::{NonZeroU64, NonZeroUsize};
use std::ptr;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use vstd::prelude::*;

mod loader {
    use super::*;
    #[cfg(feature = "cuda")]
    use std::collections::BTreeMap;
    #[cfg(feature = "cuda")]
    use std::sync::{Mutex, OnceLock};

    pub const CU_POINTER_ATTRIBUTE_SYNC_MEMOPS: i32 = 6;
    pub const DEV_ATTR_GDR_FLUSH_WRITES_OPTIONS: i32 = 117;
    pub const DEV_ATTR_GDR_WRITES_ORDERING: i32 = 118;
    pub const GDR_FLUSH_WRITES_OPTION_HOST: i32 = 1;
    pub const GDR_FLUSH_TARGET_CURRENT_CTX: i32 = 0;
    pub const GDR_FLUSH_SCOPE_TO_OWNER: i32 = 100;
    pub const STREAM_NON_BLOCKING: u32 = 1;
    pub const EVENT_DISABLE_TIMING: u32 = 2;
    pub const HOST_REGISTER_PORTABLE: u32 = 1;
    pub const HOST_REGISTER_READ_ONLY: u32 = 8;
    pub const ERROR_NOT_READY: i32 = 600;
    pub const ERROR_PEER_ACCESS_ALREADY_ENABLED: i32 = 704;
    #[cfg(feature = "cuda")]
    const ERROR_NO_DEVICE: i32 = 100;
    #[cfg(feature = "cuda")]
    const ERROR_NOT_SUPPORTED: i32 = 801;

    pub struct CudaDriver {
        pub cu_device_get_count: unsafe extern "C" fn(*mut i32) -> i32,
        pub cu_device_get: unsafe extern "C" fn(*mut i32, i32) -> i32,
        pub cu_device_get_attribute: unsafe extern "C" fn(*mut i32, i32, i32) -> i32,
        pub cu_device_primary_ctx_retain: unsafe extern "C" fn(*mut *mut c_void, i32) -> i32,
        pub cu_ctx_set_current: unsafe extern "C" fn(*mut c_void) -> i32,
        pub cu_ctx_get_current: unsafe extern "C" fn(*mut *mut c_void) -> i32,
        pub cu_ctx_push_current: unsafe extern "C" fn(*mut c_void) -> i32,
        pub cu_ctx_pop_current: unsafe extern "C" fn(*mut *mut c_void) -> i32,
        pub cu_ctx_get_device: unsafe extern "C" fn(*mut i32) -> i32,
        pub cu_stream_get_ctx: unsafe extern "C" fn(*mut c_void, *mut *mut c_void) -> i32,
        pub cu_mem_alloc: unsafe extern "C" fn(*mut u64, usize) -> i32,
        pub cu_mem_free: unsafe extern "C" fn(u64) -> i32,
        pub cu_memset_d8: unsafe extern "C" fn(u64, u8, usize) -> i32,
        pub cu_mem_host_alloc: unsafe extern "C" fn(*mut *mut c_void, usize, u32) -> i32,
        pub cu_mem_free_host: unsafe extern "C" fn(*mut c_void) -> i32,
        pub cu_mem_host_register: unsafe extern "C" fn(*mut c_void, usize, u32) -> i32,
        pub cu_mem_host_unregister: unsafe extern "C" fn(*mut c_void) -> i32,
        pub cu_stream_create: unsafe extern "C" fn(*mut *mut c_void, u32) -> i32,
        pub cu_stream_destroy: unsafe extern "C" fn(*mut c_void) -> i32,
        pub cu_event_create: unsafe extern "C" fn(*mut *mut c_void, u32) -> i32,
        pub cu_event_destroy: unsafe extern "C" fn(*mut c_void) -> i32,
        pub cu_memcpy_async: unsafe extern "C" fn(u64, u64, usize, *mut c_void) -> i32,
        pub cu_event_record: unsafe extern "C" fn(*mut c_void, *mut c_void) -> i32,
        pub cu_stream_wait_event: unsafe extern "C" fn(*mut c_void, *mut c_void, u32) -> i32,
        pub cu_event_query: unsafe extern "C" fn(*mut c_void) -> i32,
        pub cu_stream_synchronize: unsafe extern "C" fn(*mut c_void) -> i32,
        pub cu_flush_gdr_writes: Option<unsafe extern "C" fn(i32, i32) -> i32>,
        pub cu_device_can_access_peer: unsafe extern "C" fn(*mut i32, i32, i32) -> i32,
        pub cu_ctx_enable_peer_access: unsafe extern "C" fn(*mut c_void, u32) -> i32,
        pub cu_pointer_get_attribute: unsafe extern "C" fn(*mut c_void, i32, u64) -> i32,
        pub cu_pointer_set_attribute: unsafe extern "C" fn(*const c_void, i32, u64) -> i32,
    }

    #[cfg(feature = "cuda")]
    static CUDA_DRIVER: OnceLock<Result<CudaDriver, i32>> = OnceLock::new();
    #[cfg(feature = "cuda")]
    static PRIMARY_CTXS: OnceLock<Mutex<BTreeMap<u32, CudaCtx>>> = OnceLock::new();

    #[cfg(feature = "cuda")]
    unsafe fn load_sym<T: Copy>(handle: *mut c_void, name: &'static [u8]) -> Result<T, i32> {
        // SAFETY: `handle` is an open `dlopen` handle and `name` is a NUL-terminated static literal.
        let sym = unsafe { libc::dlsym(handle, name.as_ptr().cast()) };
        if sym.is_null() {
            return Err(ERROR_NOT_SUPPORTED);
        }
        // SAFETY: `T` is a C function pointer matching the resolved CUDA Driver symbol ABI.
        Ok(unsafe { std::mem::transmute_copy(&sym) })
    }

    #[cfg(feature = "cuda")]
    unsafe fn try_load_sym<T: Copy>(handle: *mut c_void, name: &'static [u8]) -> Option<T> {
        // SAFETY: `handle` is an open `dlopen` handle and `name` is a NUL-terminated static literal.
        let sym = unsafe { libc::dlsym(handle, name.as_ptr().cast()) };
        if sym.is_null() {
            None
        } else {
            Some(unsafe { std::mem::transmute_copy(&sym) })
        }
    }

    #[cfg(feature = "cuda")]
    fn load_driver() -> Result<CudaDriver, i32> {
        // SAFETY: Static NUL-terminated SONAME literals; `RTLD_LAZY | RTLD_LOCAL` avoids build-time linkage.
        let mut h =
            unsafe { libc::dlopen(c"libcuda.so.1".as_ptr(), libc::RTLD_LAZY | libc::RTLD_LOCAL) };
        if h.is_null() {
            // SAFETY: Fallback NUL-terminated library name.
            h = unsafe { libc::dlopen(c"libcuda.so".as_ptr(), libc::RTLD_LAZY | libc::RTLD_LOCAL) };
        }
        if h.is_null() {
            return Err(ERROR_NO_DEVICE);
        }
        // SAFETY: Every symbol name is NUL-terminated and matches the NVIDIA CUDA Driver API.
        unsafe {
            let cu_init: unsafe extern "C" fn(u32) -> i32 = load_sym(h, b"cuInit\0")?;
            let rc = cu_init(0);
            if rc != 0 {
                return Err(rc);
            }
            Ok(CudaDriver {
                cu_device_get_count: load_sym(h, b"cuDeviceGetCount\0")?,
                cu_device_get: load_sym(h, b"cuDeviceGet\0")?,
                cu_device_get_attribute: load_sym(h, b"cuDeviceGetAttribute\0")?,
                cu_device_primary_ctx_retain: load_sym(h, b"cuDevicePrimaryCtxRetain\0")?,
                cu_ctx_set_current: load_sym(h, b"cuCtxSetCurrent\0")?,
                cu_ctx_get_current: load_sym(h, b"cuCtxGetCurrent\0")?,
                cu_ctx_push_current: load_sym(h, b"cuCtxPushCurrent_v2\0")?,
                cu_ctx_pop_current: load_sym(h, b"cuCtxPopCurrent_v2\0")?,
                cu_ctx_get_device: load_sym(h, b"cuCtxGetDevice\0")?,
                cu_stream_get_ctx: load_sym(h, b"cuStreamGetCtx\0")?,
                cu_mem_alloc: load_sym(h, b"cuMemAlloc_v2\0")?,
                cu_mem_free: load_sym(h, b"cuMemFree_v2\0")?,
                cu_memset_d8: load_sym(h, b"cuMemsetD8_v2\0")?,
                cu_mem_host_alloc: load_sym(h, b"cuMemHostAlloc\0")?,
                cu_mem_free_host: load_sym(h, b"cuMemFreeHost\0")?,
                cu_mem_host_register: load_sym(h, b"cuMemHostRegister_v2\0")?,
                cu_mem_host_unregister: load_sym(h, b"cuMemHostUnregister\0")?,
                cu_stream_create: load_sym(h, b"cuStreamCreate\0")?,
                cu_stream_destroy: load_sym(h, b"cuStreamDestroy_v2\0")?,
                cu_event_create: load_sym(h, b"cuEventCreate\0")?,
                cu_event_destroy: load_sym(h, b"cuEventDestroy_v2\0")?,
                cu_memcpy_async: load_sym(h, b"cuMemcpyAsync\0")?,
                cu_event_record: load_sym(h, b"cuEventRecord\0")?,
                cu_stream_wait_event: load_sym(h, b"cuStreamWaitEvent\0")?,
                cu_event_query: load_sym(h, b"cuEventQuery\0")?,
                cu_stream_synchronize: load_sym(h, b"cuStreamSynchronize\0")?,
                cu_flush_gdr_writes: try_load_sym(h, b"cuFlushGPUDirectRDMAWrites\0"),
                cu_device_can_access_peer: load_sym(h, b"cuDeviceCanAccessPeer\0")?,
                cu_ctx_enable_peer_access: load_sym(h, b"cuCtxEnablePeerAccess\0")?,
                cu_pointer_get_attribute: load_sym(h, b"cuPointerGetAttribute\0")?,
                cu_pointer_set_attribute: load_sym(h, b"cuPointerSetAttribute\0")?,
            })
        }
    }

    pub fn driver() -> Result<&'static CudaDriver, DriverError> {
        #[cfg(feature = "cuda")]
        match CUDA_DRIVER.get_or_init(load_driver) {
            Ok(drv) => Ok(drv),
            Err(ERROR_NO_DEVICE) => Err(DriverError::DriverUnavailable),
            Err(code) => Err(DriverError::Cuda(*code)),
        }
        #[cfg(not(feature = "cuda"))]
        Err(DriverError::FeatureDisabled)
    }

    pub fn check_cu(code: i32) -> Result<(), DriverError> {
        if code == 0 {
            Ok(())
        } else {
            Err(DriverError::Cuda(code))
        }
    }

    pub struct CtxPushGuard<'a> {
        drv: &'a CudaDriver,
        pushed: bool,
    }

    impl<'a> CtxPushGuard<'a> {
        pub fn push(drv: &'a CudaDriver, ctx: *mut c_void) -> Result<Self, DriverError> {
            // SAFETY: `ctx` is a retained `CUcontext` handle.
            check_cu(unsafe { (drv.cu_ctx_push_current)(ctx) })?;
            Ok(Self { drv, pushed: true })
        }

        pub fn push_ctx(drv: &'a CudaDriver, ctx: &CudaCtx) -> Result<Self, DriverError> {
            Self::push(drv, ctx.inner.raw)
        }
    }

    impl Drop for CtxPushGuard<'_> {
        fn drop(&mut self) {
            if self.pushed {
                let mut popped: *mut c_void = ptr::null_mut();
                // SAFETY: Balances the `cuCtxPushCurrent_v2` performed in `CtxPushGuard::push`.
                let _ = unsafe { (self.drv.cu_ctx_pop_current)(&mut popped) };
                self.pushed = false;
            }
        }
    }

    pub fn retain_primary(device: u32) -> Result<(&'static CudaDriver, CudaCtx), DriverError> {
        #[cfg(feature = "cuda")]
        {
            if device > i32::MAX as u32 {
                return Err(DriverError::InvalidArgument);
            }
            let drv = driver()?;
            let map = PRIMARY_CTXS.get_or_init(|| Mutex::new(BTreeMap::new()));
            let mut guard = map.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(existing) = guard.get(&device) {
                return Ok((drv, existing.clone()));
            }
            let mut cu_dev = 0i32;
            // SAFETY: `cu_dev` is a valid out-pointer; `device` fits in `i32`.
            check_cu(unsafe { (drv.cu_device_get)(&mut cu_dev, device as i32) })?;
            let mut raw_ctx: *mut c_void = ptr::null_mut();
            // SAFETY: `cu_dev` is a valid CUDA device handle.
            check_cu(unsafe { (drv.cu_device_primary_ctx_retain)(&mut raw_ctx, cu_dev) })?;
            let ctx = CudaCtx::from_raw(raw_ctx, device);
            guard.insert(device, ctx.clone());
            Ok((drv, ctx))
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = device;
            Err(DriverError::FeatureDisabled)
        }
    }

    pub fn current_or_primary() -> Result<(&'static CudaDriver, CudaCtx), DriverError> {
        let drv = driver()?;
        let mut cur: *mut c_void = ptr::null_mut();
        // SAFETY: `cur` is a valid out-pointer.
        check_cu(unsafe { (drv.cu_ctx_get_current)(&mut cur) })?;
        if cur.is_null() {
            let (drv, ctx) = retain_primary(0)?;
            // SAFETY: `ctx.inner.raw` is a retained primary context for device 0.
            check_cu(unsafe { (drv.cu_ctx_set_current)(ctx.inner.raw) })?;
            Ok((drv, ctx))
        } else {
            let mut cu_dev = 0i32;
            // SAFETY: `cur` is non-null and current on this thread.
            let rc = unsafe { (drv.cu_ctx_get_device)(&mut cu_dev) };
            Ok((
                drv,
                CudaCtx::from_raw(
                    cur,
                    if rc == 0 && cu_dev >= 0 {
                        cu_dev as u32
                    } else {
                        0
                    },
                ),
            ))
        }
    }
}

struct RawCudaCtx {
    raw: *mut c_void,
    device: u32,
}
// SAFETY: `CUcontext` handles are valid across host threads under push/pop guards.
unsafe impl Send for RawCudaCtx {}
// SAFETY: Sharing an immutable `CUcontext` handle across threads is safe in CUDA Driver API.
unsafe impl Sync for RawCudaCtx {}

struct RawCudaStream {
    raw: AtomicUsize,
    ctx: CudaCtx,
    owned: bool,
}
// SAFETY: `CUstream` handles are thread-safe across host threads under context push/pop guards.
unsafe impl Send for RawCudaStream {}
// SAFETY: Stream enqueue is driver-synchronized; owned handles destroy once on final `Arc` drop.
unsafe impl Sync for RawCudaStream {}
impl Drop for RawCudaStream {
    fn drop(&mut self) {
        if self.owned {
            let raw = self.raw.swap(0, Ordering::AcqRel);
            if raw != 0 {
                if let Ok(drv) = loader::driver() {
                    if let Ok(_p) = loader::CtxPushGuard::push_ctx(drv, &self.ctx) {
                        // SAFETY: `raw` is a live owned `CUstream` destroyed once.
                        let _ =
                            unsafe { (drv.cu_stream_destroy)(ptr::without_provenance_mut(raw)) };
                    }
                }
            }
        }
    }
}

struct RawCudaEvent {
    raw: AtomicUsize,
    ctx: CudaCtx,
}
// SAFETY: `CUevent` handles are thread-safe across host threads under context push/pop guards.
unsafe impl Send for RawCudaEvent {}
// SAFETY: Event record/query is thread-safe in the CUDA Driver API.
unsafe impl Sync for RawCudaEvent {}
impl Drop for RawCudaEvent {
    fn drop(&mut self) {
        let raw = self.raw.swap(0, Ordering::AcqRel);
        if raw != 0 {
            if let Ok(drv) = loader::driver() {
                if let Ok(_p) = loader::CtxPushGuard::push_ctx(drv, &self.ctx) {
                    // SAFETY: `raw` is a live owned `CUevent` destroyed once.
                    let _ = unsafe { (drv.cu_event_destroy)(ptr::without_provenance_mut(raw)) };
                }
            }
        }
    }
}

struct RawHostReg {
    ptr: AtomicUsize,
    ctx: CudaCtx,
    owned: bool,
    _keep_alive: Option<DmaKeepAlive>,
}
// SAFETY: `RawHostReg` retains `_keep_alive` until after `cuMemHostUnregister` finishes.
unsafe impl Send for RawHostReg {}
// SAFETY: Sharing `&RawHostReg` exposes only atomic handle state and immutable metadata.
unsafe impl Sync for RawHostReg {}
impl Drop for RawHostReg {
    fn drop(&mut self) {
        let ptr = self.ptr.swap(0, Ordering::AcqRel);
        if self.owned && ptr != 0 {
            if let Ok(drv) = loader::driver() {
                if let Ok(_p) = loader::CtxPushGuard::push_ctx(drv, &self.ctx) {
                    // SAFETY: `ptr` was registered via `cuMemHostRegister_v2` and `_keep_alive` is still live.
                    let _ =
                        unsafe { (drv.cu_mem_host_unregister)(ptr::without_provenance_mut(ptr)) };
                }
            }
        }
    }
}

struct RawDeviceSlab {
    dptr: AtomicU64,
    byte_len: usize,
    ctx: CudaCtx,
    owned: bool,
    _keep_alive: Option<DmaKeepAlive>,
}
// SAFETY: `RawDeviceSlab` owns a CUDA device pointer or retains an external keep-alive owner.
unsafe impl Send for RawDeviceSlab {}
// SAFETY: Sharing `&RawDeviceSlab` exposes only immutable metadata and atomic teardown state.
unsafe impl Sync for RawDeviceSlab {}
impl Drop for RawDeviceSlab {
    fn drop(&mut self) {
        if self.owned {
            let dptr = self.dptr.swap(0, Ordering::AcqRel);
            if dptr != 0 {
                if let Ok(drv) = loader::driver() {
                    if let Ok(_p) = loader::CtxPushGuard::push_ctx(drv, &self.ctx) {
                        // SAFETY: `dptr` was allocated via `cuMemAlloc_v2` and is freed once.
                        let _ = unsafe { (drv.cu_mem_free)(dptr) };
                    }
                }
            }
        }
    }
}

impl Clone for CudaCtx {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}
impl Clone for CudaDeviceSlab {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}
impl Clone for CudaStream {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}
impl Clone for CudaEvent {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}
impl Clone for CudaHostRegistration {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}

impl Clone for ExternalDeviceSlab {
    fn clone(&self) -> Self {
        Self {
            base_addr: self.base_addr,
            byte_len: self.byte_len,
            keep_alive: self.keep_alive.clone(),
        }
    }
}

impl fmt::Debug for ExternalDeviceSlab {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ExternalDeviceSlab")
            .field("base_addr", &self.base_addr)
            .field("byte_len", &self.byte_len)
            .field("has_keep_alive", &self.keep_alive.is_some())
            .finish()
    }
}

impl ExternalDeviceSlab {
    /// Adopt an externally mapped GPU device slab (e.g., fixed-address CUDA VMM state pool).
    ///
    /// # Safety
    /// `[base_addr, base_addr + byte_len)` must remain permanently mapped RW device memory on
    /// the target GPU until `keep_alive` drops (or until all referencing CUDA handles drain).
    pub unsafe fn from_raw_parts(
        base_addr: DeviceAddr,
        byte_len: usize,
        keep_alive: Option<DmaKeepAlive>,
    ) -> Result<Self, DriverError> {
        let raw = base_addr.get();
        if byte_len == 0
            || base_addr.checked_add(byte_len as u64).is_none()
            || (raw as usize).checked_add(byte_len).is_none()
        {
            return Err(DriverError::InvalidArgument);
        }
        Ok(Self {
            base_addr,
            byte_len,
            keep_alive,
        })
    }

    pub fn keep_alive(&self) -> Option<&DmaKeepAlive> {
        self.keep_alive.as_ref()
    }
}

impl ExternalStream {
    /// Wrap a non-null raw `CUstream` pointer without taking destroy ownership.
    ///
    /// # Safety
    /// `raw` must be a valid non-null `CUstream` that outlives any adopted `CudaStream`.
    pub unsafe fn from_raw_ptr(raw: *mut c_void) -> Result<Self, DriverError> {
        NonZeroUsize::new(raw.addr())
            .map(Self)
            .ok_or(DriverError::InvalidArgument)
    }
}

impl CudaCtx {
    fn from_raw(raw: *mut c_void, device: u32) -> Self {
        Self {
            inner: Arc::new(RawCudaCtx { raw, device }),
        }
    }
}

verus! {

/// Guaranteed non-zero 64-bit GPU virtual device address.
#[verifier::external_body]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DeviceAddr(NonZeroU64);

impl DeviceAddr {
    pub uninterp spec fn addr_spec(self) -> u64;

    #[verifier::external_body]
    pub const fn new(raw: u64) -> (r: Option<Self>)
        ensures
            raw == 0 <==> r is None,
            r matches Some(a) ==> a.addr_spec() == raw && a.addr_spec() != 0,
    {
        match NonZeroU64::new(raw) {
            Some(nz) => Some(Self(nz)),
            None => None,
        }
    }

    #[verifier::external_body]
    pub const fn from_non_zero(raw: NonZeroU64) -> (r: Self)
        ensures
            r.addr_spec() == raw.get() && r.addr_spec() != 0,
    {
        Self(raw)
    }

    #[verifier::external_body]
    pub const fn as_non_zero(self) -> NonZeroU64 {
        self.0
    }

    #[verifier::external_body]
    pub const fn get(self) -> (r: u64)
        ensures
            r == self.addr_spec() && r != 0,
    {
        self.0.get()
    }

    #[verifier::external_body]
    pub const fn checked_add(self, bytes: u64) -> (r: Option<Self>)
        ensures
            r matches Some(a) ==> a.addr_spec() == self.addr_spec() + bytes && a.addr_spec() != 0,
            r is None <==> self.addr_spec() + bytes > u64::MAX,
    {
        match self.0.get().checked_add(bytes) {
            Some(v) => Self::new(v),
            None => None,
        }
    }
}

/// Externally owned CUDA stream handle (`CUstream` cast to `NonZeroUsize`).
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

/// Externally allocated permanently mapped GPU device slab.
#[verifier::external_body]
pub struct ExternalDeviceSlab {
    base_addr: DeviceAddr,
    byte_len: usize,
    keep_alive: Option<DmaKeepAlive>,
}

impl ExternalDeviceSlab {
    pub uninterp spec fn base_addr_spec(&self) -> u64;

    pub uninterp spec fn byte_len_spec(&self) -> usize;

    #[verifier::external_body]
    pub fn base_addr(&self) -> (r: DeviceAddr)
        ensures
            r.addr_spec() == self.base_addr_spec(),
    {
        self.base_addr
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

/// GPUDirect RDMA write ordering level reported by the CUDA Driver.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GdrWritesOrdering {
    None,
    Owner,
    AllDevices,
}

/// Retained CUDA primary context handle bound to a GPU device ordinal.
#[verifier::external_body]
pub struct CudaCtx {
    inner: Arc<RawCudaCtx>,
}

impl CudaCtx {
    #[verifier::external_body]
    pub fn retain_primary(device: u32) -> Result<Self, DriverError> {
        Ok(loader::retain_primary(device)?.1)
    }

    #[verifier::external_body]
    pub fn current_or_primary() -> Result<Self, DriverError> {
        Ok(loader::current_or_primary()?.1)
    }

    #[verifier::external_body]
    pub fn device(&self) -> u32 {
        self.inner.device
    }

    #[verifier::external_body]
    pub fn as_raw(&self) -> usize {
        self.inner.raw.addr()
    }
}

/// Owned or externally adopted GPU device memory slab.
#[verifier::external_body]
pub struct CudaDeviceSlab {
    inner: Arc<RawDeviceSlab>,
}

impl CudaDeviceSlab {
    #[verifier::external_body]
    pub fn alloc(device: u32, byte_len: usize) -> Result<Self, DriverError> {
        if byte_len == 0 {
            return Err(DriverError::InvalidArgument);
        }
        let (drv, ctx) = loader::retain_primary(device)?;
        let _push = loader::CtxPushGuard::push_ctx(drv, &ctx)?;
        let mut dptr = 0u64;
        // SAFETY: `dptr` is a valid out-pointer under the pushed device context.
        loader::check_cu(unsafe { (drv.cu_mem_alloc)(&mut dptr, byte_len) })?;
        // SAFETY: `dptr` is a freshly allocated `byte_len`-byte device buffer.
        if let Err(err) = loader::check_cu(unsafe { (drv.cu_memset_d8)(dptr, 0, byte_len) }) {
            // SAFETY: Reclaim `dptr` on initialization failure.
            let _ = unsafe { (drv.cu_mem_free)(dptr) };
            return Err(err);
        }
        Ok(
            Self {
                inner: Arc::new(
                    RawDeviceSlab {
                        dptr: AtomicU64::new(dptr),
                        byte_len,
                        ctx,
                        owned: true,
                        _keep_alive: None,
                    },
                ),
            },
        )
    }

    #[verifier::external_body]
    pub fn adopt_external(device: u32, slab: ExternalDeviceSlab) -> Result<Self, DriverError> {
        let (_drv, ctx) = loader::retain_primary(device)?;
        Ok(
            Self {
                inner: Arc::new(
                    RawDeviceSlab {
                        dptr: AtomicU64::new(slab.base_addr.get()),
                        byte_len: slab.byte_len,
                        ctx,
                        owned: false,
                        _keep_alive: slab.keep_alive,
                    },
                ),
            },
        )
    }

    #[verifier::external_body]
    pub fn base_addr(&self) -> Result<DeviceAddr, DriverError> {
        DeviceAddr::new(self.inner.dptr.load(Ordering::Acquire)).ok_or(DriverError::Closed)
    }

    /// Compute a bounds-checked device address at `[offset, offset + len)` within this slab.
    #[verifier::external_body]
    pub fn offset_addr(&self, offset: usize, len: usize) -> Result<u64, DriverError> {
        let end = offset.checked_add(len).ok_or(DriverError::InvalidArgument)?;
        if end > self.inner.byte_len {
            return Err(DriverError::InvalidArgument);
        }
        let base = self.base_addr()?.get();
        base.checked_add(offset as u64).ok_or(DriverError::InvalidArgument)
    }

    #[verifier::external_body]
    pub fn byte_len(&self) -> usize {
        self.inner.byte_len
    }

    #[verifier::external_body]
    pub fn device(&self) -> u32 {
        self.inner.ctx.device()
    }

    #[verifier::external_body]
    pub fn is_owned(&self) -> bool {
        self.inner.owned
    }

    #[verifier::external_body]
    pub fn keep_alive(&self) -> DmaKeepAlive {
        DmaKeepAlive::from_arc(Arc::clone(&self.inner) as Arc<dyn Any + Send + Sync>)
    }

    /// Enable `CU_POINTER_ATTRIBUTE_SYNC_MEMOPS` for GPUDirect RDMA peer visibility.
    #[verifier::external_body]
    pub fn enable_sync_memops(&self) -> Result<(), DriverError> {
        let drv = loader::driver()?;
        let dptr = self.inner.dptr.load(Ordering::Acquire);
        if dptr == 0 {
            return Err(DriverError::Closed);
        }
        let _push = loader::CtxPushGuard::push_ctx(drv, &self.inner.ctx)?;
        let sync_val = 1u32;
        // SAFETY: `sync_val` is a valid `u32` and `dptr` is a live device pointer on this context.
        loader::check_cu(
            unsafe {
                (drv.cu_pointer_set_attribute)(
                    (&sync_val as *const u32).cast(),
                    loader::CU_POINTER_ATTRIBUTE_SYNC_MEMOPS,
                    dptr,
                )
            },
        )
    }
}

/// Non-blocking CUDA stream handle (owned or externally adopted).
#[verifier::external_body]
pub struct CudaStream {
    inner: Arc<RawCudaStream>,
}

impl CudaStream {
    #[verifier::external_body]
    pub fn new(device: u32) -> Result<Self, DriverError> {
        let (drv, ctx) = loader::retain_primary(device)?;
        let _push = loader::CtxPushGuard::push_ctx(drv, &ctx)?;
        let mut raw: *mut c_void = ptr::null_mut();
        // SAFETY: `raw` is a valid out-pointer under the pushed device context.
        loader::check_cu(unsafe { (drv.cu_stream_create)(&mut raw, loader::STREAM_NON_BLOCKING) })?;
        Ok(
            Self {
                inner: Arc::new(
                    RawCudaStream { raw: AtomicUsize::new(raw.addr()), ctx, owned: true },
                ),
            },
        )
    }

    #[verifier::external_body]
    pub fn adopt_external(device: u32, ext: ExternalStream) -> Result<Self, DriverError> {
        let (drv, dev_ctx) = loader::retain_primary(device)?;
        let _push = loader::CtxPushGuard::push_ctx(drv, &dev_ctx)?;
        let mut cu_dev = 0i32;
        // SAFETY: `cu_dev` is a valid out-pointer.
        loader::check_cu(unsafe { (drv.cu_device_get)(&mut cu_dev, device as i32) })?;
        let mut stream_ctx: *mut c_void = ptr::null_mut();
        // SAFETY: `ext` carries a caller-validated non-null `CUstream` handle.
        loader::check_cu(
            unsafe {
                (drv.cu_stream_get_ctx)(
                    ptr::without_provenance_mut(ext.as_usize()),
                    &mut stream_ctx,
                )
            },
        )?;
        if stream_ctx.is_null() {
            return Err(DriverError::InvalidArgument);
        }
        if stream_ctx != dev_ctx.inner.raw {
            let _sp = loader::CtxPushGuard::push(drv, stream_ctx)?;
            let mut sdev = -1i32;
            // SAFETY: `stream_ctx` is pushed current on this thread.
            loader::check_cu(unsafe { (drv.cu_ctx_get_device)(&mut sdev) })?;
            if sdev != cu_dev {
                return Err(DriverError::InvalidArgument);
            }
        }
        Ok(
            Self {
                inner: Arc::new(
                    RawCudaStream {
                        raw: AtomicUsize::new(ext.as_usize()),
                        ctx: CudaCtx::from_raw(stream_ctx, device),
                        owned: false,
                    },
                ),
            },
        )
    }

    #[verifier::external_body]
    pub fn device(&self) -> u32 {
        self.inner.ctx.device()
    }

    #[verifier::external_body]
    pub fn as_raw(&self) -> usize {
        self.inner.raw.load(Ordering::Acquire)
    }

    #[verifier::external_body]
    pub fn is_owned(&self) -> bool {
        self.inner.owned
    }

    #[verifier::external_body]
    pub fn synchronize(&self) -> Result<(), DriverError> {
        let drv = loader::driver()?;
        let raw = self.inner.raw.load(Ordering::Acquire);
        if raw == 0 {
            return Err(DriverError::Closed);
        }
        let _push = loader::CtxPushGuard::push_ctx(drv, &self.inner.ctx)?;
        // SAFETY: `raw` is a live `CUstream` under its owning context.
        loader::check_cu(unsafe { (drv.cu_stream_synchronize)(ptr::without_provenance_mut(raw)) })
    }

    #[verifier::external_body]
    pub fn destroy(self) -> Result<(), DriverError> {
        let drv = loader::driver()?;
        if !self.inner.owned {
            self.inner.raw.store(0, Ordering::Release);
            return Ok(());
        }
        let raw = self.inner.raw.swap(0, Ordering::AcqRel);
        if raw == 0 {
            return Ok(());
        }
        let _push = loader::CtxPushGuard::push_ctx(drv, &self.inner.ctx)?;
        // SAFETY: `raw` was atomically claimed once for destruction.
        loader::check_cu(unsafe { (drv.cu_stream_destroy)(ptr::without_provenance_mut(raw)) })
    }
}

/// Disable-timing CUDA event handle for asynchronous stream fences and non-blocking polling.
#[verifier::external_body]
pub struct CudaEvent {
    inner: Arc<RawCudaEvent>,
}

impl CudaEvent {
    #[verifier::external_body]
    pub fn new(device: u32) -> Result<Self, DriverError> {
        let (drv, ctx) = loader::retain_primary(device)?;
        let _push = loader::CtxPushGuard::push_ctx(drv, &ctx)?;
        let mut raw: *mut c_void = ptr::null_mut();
        // SAFETY: `raw` is a valid out-pointer under the pushed device context.
        loader::check_cu(unsafe { (drv.cu_event_create)(&mut raw, loader::EVENT_DISABLE_TIMING) })?;
        Ok(Self { inner: Arc::new(RawCudaEvent { raw: AtomicUsize::new(raw.addr()), ctx }) })
    }

    #[verifier::external_body]
    pub fn record(&self, stream: &CudaStream) -> Result<(), DriverError> {
        let drv = loader::driver()?;
        let ev = self.inner.raw.load(Ordering::Acquire);
        let st = stream.inner.raw.load(Ordering::Acquire);
        if ev == 0 || st == 0 {
            return Err(DriverError::Closed);
        }
        let _push = loader::CtxPushGuard::push_ctx(drv, &stream.inner.ctx)?;
        // SAFETY: Both `ev` and `st` are live CUDA handles under `stream`'s context.
        loader::check_cu(
            unsafe {
                (drv.cu_event_record)(
                    ptr::without_provenance_mut(ev),
                    ptr::without_provenance_mut(st),
                )
            },
        )
    }

    /// Non-blocking completion query: `Ok(true)` if ready, `Ok(false)` if `CUDA_ERROR_NOT_READY`.
    #[verifier::external_body]
    pub fn query(&self) -> Result<bool, DriverError> {
        let drv = loader::driver()?;
        let ev = self.inner.raw.load(Ordering::Acquire);
        if ev == 0 {
            return Err(DriverError::Closed);
        }
        let _push = loader::CtxPushGuard::push_ctx(drv, &self.inner.ctx)?;
        // SAFETY: `ev` is a live `CUevent` handle under its owning context.
        match unsafe { (drv.cu_event_query)(ptr::without_provenance_mut(ev)) } {
            0 => Ok(true),
            loader::ERROR_NOT_READY => Ok(false),
            code => Err(DriverError::Cuda(code)),
        }
    }

    #[verifier::external_body]
    pub fn device(&self) -> u32 {
        self.inner.ctx.device()
    }

    #[verifier::external_body]
    pub fn as_raw(&self) -> usize {
        self.inner.raw.load(Ordering::Acquire)
    }

    #[verifier::external_body]
    pub fn destroy(self) -> Result<(), DriverError> {
        let drv = loader::driver()?;
        let raw = self.inner.raw.swap(0, Ordering::AcqRel);
        if raw == 0 {
            return Ok(());
        }
        let _push = loader::CtxPushGuard::push_ctx(drv, &self.inner.ctx)?;
        // SAFETY: `raw` was atomically claimed once for explicit destruction.
        loader::check_cu(unsafe { (drv.cu_event_destroy)(ptr::without_provenance_mut(raw)) })
    }
}

/// RAII handle for portable CUDA host memory registration (`cuMemHostRegister_v2`).
#[verifier::external_body]
pub struct CudaHostRegistration {
    inner: Arc<RawHostReg>,
}

impl CudaHostRegistration {
    #[verifier::external_body]
    pub fn as_raw(&self) -> usize {
        self.inner.ptr.load(Ordering::Acquire)
    }
}

#[verifier::external_body]
pub fn device_count() -> Result<u32, DriverError> {
    let drv = loader::driver()?;
    let mut count = 0i32;
    // SAFETY: `count` is a valid out-pointer.
    loader::check_cu(unsafe { (drv.cu_device_get_count)(&mut count) })?;
    Ok(count.max(0) as u32)
}

#[verifier::external_body]
pub fn stream_wait_event(stream: &CudaStream, event: &CudaEvent) -> Result<(), DriverError> {
    let drv = loader::driver()?;
    let st = stream.inner.raw.load(Ordering::Acquire);
    let ev = event.inner.raw.load(Ordering::Acquire);
    if st == 0 || ev == 0 {
        return Err(DriverError::Closed);
    }
    let _push = loader::CtxPushGuard::push_ctx(drv, &stream.inner.ctx)?;
    // SAFETY: Both `st` and `ev` are live CUDA handles; flags = 0 per CUDA Driver API.
    loader::check_cu(
        unsafe {
            (drv.cu_stream_wait_event)(
                ptr::without_provenance_mut(st),
                ptr::without_provenance_mut(ev),
                0,
            )
        },
    )
}

/// Enqueue an asynchronous H2D, D2H, or D2D copy via unified `cuMemcpyAsync`.
///
/// # Safety
/// `[src, src + len)` and `[dst, dst + len)` must be valid pinned-host or device UVA ranges
/// remaining live until `stream` completes this copy.
#[verifier::external_body]
pub unsafe fn memcpy_async(dst: u64, src: u64, len: usize, stream: &CudaStream) -> Result<
    (),
    DriverError,
> {
    let drv = loader::driver()?;
    if dst == 0 || src == 0 {
        return Err(DriverError::InvalidArgument);
    }
    if len == 0 {
        return Ok(());
    }
    let st = stream.inner.raw.load(Ordering::Acquire);
    if st == 0 {
        return Err(DriverError::Closed);
    }
    let _push = loader::CtxPushGuard::push_ctx(drv, &stream.inner.ctx)?;
    // SAFETY: Caller guarantees valid UVA/pinned addresses for `len` bytes until completion.
    loader::check_cu(
        unsafe { (drv.cu_memcpy_async)(dst, src, len, ptr::without_provenance_mut(st)) },
    )
}

/// Pin an existing host buffer for portable multi-GPU DMA via `cuMemHostRegister_v2`.
///
/// # Safety
/// `[ptr, ptr + len)` must remain mapped host memory until unregistered or dropped via `keep_alive`.
#[verifier::external_body]
pub unsafe fn host_register_portable(
    ptr: *mut u8,
    len: usize,
    keep_alive: Option<DmaKeepAlive>,
) -> Result<CudaHostRegistration, DriverError> {
    if ptr.is_null() || len == 0 || ptr.addr().checked_add(len).is_none() {
        return Err(DriverError::InvalidArgument);
    }
    let (drv, ctx) = loader::current_or_primary()?;
    // SAFETY: Caller guarantees `[ptr, ptr + len)` is live host memory retained by `keep_alive`.
    loader::check_cu(
        unsafe { (drv.cu_mem_host_register)(ptr.cast(), len, loader::HOST_REGISTER_PORTABLE) },
    )?;
    Ok(
        CudaHostRegistration {
            inner: Arc::new(
                RawHostReg {
                    ptr: AtomicUsize::new(ptr.addr()),
                    ctx,
                    owned: true,
                    _keep_alive: keep_alive,
                },
            ),
        },
    )
}

/// Safe bounds-checked portable host registration for a `HostSlab` (pins `keep_alive`).
#[verifier::external_body]
pub fn host_register_slab(slab: &HostSlab) -> Result<CudaHostRegistration, DriverError> {
    let ptr = slab.as_ptr().cast_mut();
    let len = slab.byte_len();
    if ptr.is_null() || len == 0 || ptr.addr().checked_add(len).is_none() {
        return Err(DriverError::InvalidArgument);
    }
    let (drv, ctx) = loader::current_or_primary()?;
    let flags = loader::HOST_REGISTER_PORTABLE | if slab.is_read_only() {
        loader::HOST_REGISTER_READ_ONLY
    } else {
        0
    };
    // SAFETY: `slab` is live and retained by `keep_alive` until after `cuMemHostUnregister`.
    loader::check_cu(unsafe { (drv.cu_mem_host_register)(ptr.cast(), len, flags) })?;
    Ok(
        CudaHostRegistration {
            inner: Arc::new(
                RawHostReg {
                    ptr: AtomicUsize::new(ptr.addr()),
                    ctx,
                    owned: true,
                    _keep_alive: Some(slab.keep_alive()),
                },
            ),
        },
    )
}

/// Safe bounds-checked asynchronous host-to-device copy via `cuMemcpyAsync`.
#[verifier::external_body]
pub fn memcpy_h2d_async(
    dst: &CudaDeviceSlab,
    dst_offset: usize,
    src: &HostSlab,
    src_offset: usize,
    len: usize,
    stream: &CudaStream,
) -> Result<(), DriverError> {
    let dst_addr = dst.offset_addr(dst_offset, len)?;
    let src_addr = src.offset_addr(src_offset, len)?;
    // SAFETY: Both slabs are live and bounds-checked above; caller orders stream completion.
    unsafe { memcpy_async(dst_addr, src_addr, len, stream) }
}

/// Safe bounds-checked asynchronous device-to-host copy via `cuMemcpyAsync`.
#[verifier::external_body]
pub fn memcpy_d2h_async(
    dst: &HostSlab,
    dst_offset: usize,
    src: &CudaDeviceSlab,
    src_offset: usize,
    len: usize,
    stream: &CudaStream,
) -> Result<(), DriverError> {
    if dst.is_read_only() {
        return Err(DriverError::InvalidArgument);
    }
    let dst_addr = dst.offset_addr(dst_offset, len)?;
    let src_addr = src.offset_addr(src_offset, len)?;
    // SAFETY: Both slabs are live, writable/readable, and bounds-checked above.
    unsafe { memcpy_async(dst_addr, src_addr, len, stream) }
}

/// Safe bounds-checked asynchronous device-to-device copy via `cuMemcpyAsync`.
#[verifier::external_body]
pub fn memcpy_d2d_async(
    dst: &CudaDeviceSlab,
    dst_offset: usize,
    src: &CudaDeviceSlab,
    src_offset: usize,
    len: usize,
    stream: &CudaStream,
) -> Result<(), DriverError> {
    let dst_addr = dst.offset_addr(dst_offset, len)?;
    let src_addr = src.offset_addr(src_offset, len)?;
    // SAFETY: Both device slabs are live and bounds-checked above.
    unsafe { memcpy_async(dst_addr, src_addr, len, stream) }
}

#[verifier::external_body]
pub fn host_unregister(reg: CudaHostRegistration) -> Result<(), DriverError> {
    let drv = loader::driver()?;
    let ptr = reg.inner.ptr.swap(0, Ordering::AcqRel);
    if !reg.inner.owned || ptr == 0 {
        return Ok(());
    }
    let _push = loader::CtxPushGuard::push_ctx(drv, &reg.inner.ctx)?;
    // SAFETY: `ptr` was registered via `cuMemHostRegister_v2` and `_keep_alive` stays live until `reg` drops.
    loader::check_cu(unsafe { (drv.cu_mem_host_unregister)(ptr::without_provenance_mut(ptr)) })
}

#[verifier::external_body]
pub fn enable_peer_access(device: u32, peer: u32) -> Result<(), DriverError> {
    if device == peer {
        return Ok(());
    }
    if device > i32::MAX as u32 || peer > i32::MAX as u32 {
        return Err(DriverError::InvalidArgument);
    }
    let (drv, ctx) = loader::retain_primary(device)?;
    let (mut cu_dev, mut cu_peer, mut can_access) = (0i32, 0i32, 0i32);
    // SAFETY: Valid out-pointers and range-checked device ordinals.
    loader::check_cu(unsafe { (drv.cu_device_get)(&mut cu_dev, device as i32) })?;
    // SAFETY: Valid out-pointer and range-checked peer ordinal.
    loader::check_cu(unsafe { (drv.cu_device_get)(&mut cu_peer, peer as i32) })?;
    // SAFETY: Valid CUDA device handles.
    loader::check_cu(unsafe { (drv.cu_device_can_access_peer)(&mut can_access, cu_dev, cu_peer) })?;
    if can_access != 0 {
        let _push = loader::CtxPushGuard::push_ctx(drv, &ctx)?;
        let (_, peer_ctx) = loader::retain_primary(peer)?;
        // SAFETY: `ctx` is pushed current and `peer_ctx` is a retained primary context.
        let rc = unsafe { (drv.cu_ctx_enable_peer_access)(peer_ctx.inner.raw, 0) };
        if rc != 0 && rc != loader::ERROR_PEER_ACCESS_ALREADY_ENABLED {
            return Err(DriverError::Cuda(rc));
        }
    }
    Ok(())
}

#[verifier::external_body]
pub fn gdr_writes_ordering(device: u32) -> Result<GdrWritesOrdering, DriverError> {
    if device > i32::MAX as u32 {
        return Err(DriverError::InvalidArgument);
    }
    let drv = loader::driver()?;
    let (mut cu_dev, mut val) = (0i32, 0i32);
    // SAFETY: Valid out-pointers and device ordinal.
    loader::check_cu(unsafe { (drv.cu_device_get)(&mut cu_dev, device as i32) })?;
    // SAFETY: Valid device handle and attribute enum.
    loader::check_cu(
        unsafe {
            (drv.cu_device_get_attribute)(&mut val, loader::DEV_ATTR_GDR_WRITES_ORDERING, cu_dev)
        },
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
pub fn gdr_flush_writes_supported(device: u32) -> Result<bool, DriverError> {
    if device > i32::MAX as u32 {
        return Err(DriverError::InvalidArgument);
    }
    let drv = loader::driver()?;
    let (mut cu_dev, mut val) = (0i32, 0i32);
    // SAFETY: Valid out-pointers and device ordinal.
    loader::check_cu(unsafe { (drv.cu_device_get)(&mut cu_dev, device as i32) })?;
    // SAFETY: Valid device handle and attribute enum.
    loader::check_cu(
        unsafe {
            (drv.cu_device_get_attribute)(
                &mut val,
                loader::DEV_ATTR_GDR_FLUSH_WRITES_OPTIONS,
                cu_dev,
            )
        },
    )?;
    Ok((val & loader::GDR_FLUSH_WRITES_OPTION_HOST) != 0 && drv.cu_flush_gdr_writes.is_some())
}

/// Flush pending GPUDirect RDMA BAR1 writes to `device` for owner-scope visibility.
#[verifier::external_body]
pub fn flush_gdr_writes(device: u32) -> Result<(), DriverError> {
    let (drv, ctx) = loader::retain_primary(device)?;
    let _push = loader::CtxPushGuard::push_ctx(drv, &ctx)?;
    let flush_fn = drv.cu_flush_gdr_writes.ok_or(DriverError::NotSupported)?;
    // SAFETY: Primary context for `device` is pushed current on this thread.
    loader::check_cu(
        unsafe { flush_fn(loader::GDR_FLUSH_TARGET_CURRENT_CTX, loader::GDR_FLUSH_SCOPE_TO_OWNER) },
    )
}

} // verus!
