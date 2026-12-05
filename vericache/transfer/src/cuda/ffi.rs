//! CUDA Driver ABI (runtime `dlopen("libcuda.so.1")`, zero build-time CUDA linkage)
//! and hardware premises for CUDA streams, events, memory, and GPUDirect RDMA visibility.
use super::*;
use std::collections::BTreeMap;
use std::ffi::{c_char, c_int, c_void};
use std::ptr;
use std::sync::{Mutex, OnceLock};

unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

const RTLD_LAZY: c_int = 1;
const RTLD_LOCAL: c_int = 0;

const CU_POINTER_ATTRIBUTE_SYNC_MEMOPS: i32 = 6;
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
    cu_pointer_set_attribute: unsafe extern "C" fn(*const c_void, i32, u64) -> i32,
}

static CUDA_DRIVER: OnceLock<Result<CudaDriver, i32>> = OnceLock::new();
static PRIMARY_CTXS: OnceLock<Mutex<BTreeMap<u32, usize>>> = OnceLock::new();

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
        cu_pointer_set_attribute: unsafe { load_sym(handle, b"cuPointerSetAttribute\0") }?,
    })
}

fn driver() -> Result<&'static CudaDriver, CudaError> {
    match CUDA_DRIVER.get_or_init(load_driver) {
        Ok(drv) => Ok(drv),
        Err(code) => Err(CudaError(*code)),
    }
}

fn retain_primary_ctx(drv: &CudaDriver, device: DeviceId) -> Result<*mut c_void, CudaError> {
    if device > i32::MAX as u32 {
        return Err(CudaError(ERROR_INVALID_DEVICE));
    }
    let map = PRIMARY_CTXS.get_or_init(|| Mutex::new(BTreeMap::new()));
    let mut guard = map.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&addr) = guard.get(&device) {
        return Ok(ptr::without_provenance_mut(addr));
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
    guard.insert(device, ctx.addr());
    Ok(ctx)
}

fn ensure_current_ctx() -> Result<&'static CudaDriver, CudaError> {
    let drv = driver()?;
    let mut cur: *mut c_void = ptr::null_mut();
    let code = unsafe { (drv.cu_ctx_get_current)(&mut cur) };
    if code != 0 {
        return Err(CudaError(code));
    }
    if cur.is_null() {
        let ctx = retain_primary_ctx(drv, 0)?;
        let code = unsafe { (drv.cu_ctx_set_current)(ctx) };
        if code != 0 {
            return Err(CudaError(code));
        }
    }
    Ok(drv)
}

fn set_device(device: DeviceId) -> Result<&'static CudaDriver, CudaError> {
    let drv = driver()?;
    let ctx = retain_primary_ctx(drv, device)?;
    let code = unsafe { (drv.cu_ctx_set_current)(ctx) };
    if code == 0 {
        Ok(drv)
    } else {
        Err(CudaError(code))
    }
}

fn enable_peer_access(drv: &CudaDriver, device: DeviceId, peer: DeviceId) -> Result<(), CudaError> {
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
        let peer_ctx = retain_primary_ctx(drv, peer)?;
        let code = unsafe { (drv.cu_ctx_enable_peer_access)(peer_ctx, 0) };
        if code != 0 && code != ERROR_PEER_ACCESS_ALREADY_ENABLED {
            return Err(CudaError(code));
        }
    }
    Ok(())
}

fn disarm_cuda_ptr(slot: &mut *mut u8) -> *mut u8 {
    let raw = *slot;
    *slot = ptr::null_mut();
    raw
}

verus! {

#[verifier::external_body]
pub(super) struct RawStreamGuard {
    raw: *mut u8,
    owned: bool,
}

impl RawStreamGuard {
    #[verifier::external_body]
    pub(super) fn new(raw: *mut u8) -> Self {
        Self { raw, owned: true }
    }

    #[verifier::external_body]
    pub(super) fn new_borrowed(raw: *mut u8) -> Self {
        Self { raw, owned: false }
    }

    #[verifier::external_body]
    pub(super) fn is_owned(&self) -> bool {
        self.owned
    }

    #[verifier::external_body]
    pub(super) fn as_ptr(&self) -> *mut u8 {
        self.raw
    }

    #[verifier::external_body]
    pub(super) fn into_raw(mut self) -> *mut u8 {
        let raw = disarm_cuda_ptr(&mut self.raw);
        std::mem::forget(self);
        raw
    }
}

impl Drop for RawStreamGuard {
    #[verifier::external_body]
    fn drop(&mut self)
        opens_invariants none
        no_unwind
    {
        let raw = disarm_cuda_ptr(&mut self.raw);
        if self.owned && !raw.is_null() {
            if let Ok(drv) = driver() {
                let _ = unsafe { (drv.cu_stream_destroy)(raw.cast()) };
            }
        }
    }
}

#[verifier::external_body]
pub(super) struct RawEventGuard(*mut u8);

impl RawEventGuard {
    #[verifier::external_body]
    pub(super) fn new(raw: *mut u8) -> Self {
        Self(raw)
    }

    #[verifier::external_body]
    pub(super) fn as_ptr(&self) -> *mut u8 {
        self.0
    }

    #[verifier::external_body]
    pub(super) fn as_raw_addr(&self) -> usize {
        self.0.addr()
    }

    #[verifier::external_body]
    pub(super) fn into_raw(mut self) -> *mut u8 {
        let raw = disarm_cuda_ptr(&mut self.0);
        std::mem::forget(self);
        raw
    }
}

impl Drop for RawEventGuard {
    #[verifier::external_body]
    fn drop(&mut self)
        opens_invariants none
        no_unwind
    {
        let raw = disarm_cuda_ptr(&mut self.0);
        if !raw.is_null() {
            if let Ok(drv) = driver() {
                let _ = unsafe { (drv.cu_event_destroy)(raw.cast()) };
            }
        }
    }
}

#[verifier::external_body]
pub(super) struct RawHostRegGuard(*mut u8);

impl RawHostRegGuard {
    #[verifier::external_body]
    pub(super) fn new(raw: *mut u8) -> Self {
        Self(raw)
    }

    #[verifier::external_body]
    pub(super) fn as_ptr(&self) -> *mut u8 {
        self.0
    }

    #[verifier::external_body]
    pub(super) fn into_raw(mut self) -> *mut u8 {
        let raw = disarm_cuda_ptr(&mut self.0);
        std::mem::forget(self);
        raw
    }
}

impl Drop for RawHostRegGuard {
    #[verifier::external_body]
    fn drop(&mut self)
        opens_invariants none
        no_unwind
    {
        let raw = disarm_cuda_ptr(&mut self.0);
        if !raw.is_null() {
            if let Ok(drv) = ensure_current_ctx() {
                let _ = unsafe { (drv.cu_mem_host_unregister)(raw.cast()) };
            }
        }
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
    let drv = set_device(device as DeviceId)?;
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
    let drv = set_device(device)?;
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
    DmaAllocation,
    CudaError,
>)
    ensures
        r matches Ok(a) ==> a.well_formed() && a.total_len() == len && a.device_spec() == Some(
            device,
        ),
{
    let drv = set_device(device)?;
    let mut dptr: u64 = 0;
    let alloc_len = len.max(1);
    status(unsafe { (drv.cu_mem_alloc)(&mut dptr, alloc_len) })?;
    if let Err(e) = status(unsafe { (drv.cu_memset_d8)(dptr, 0, alloc_len) }) {
        let _ = unsafe { (drv.cu_mem_free)(dptr) };
        return Err(e);
    }
    let ptr = ptr::without_provenance_mut::<u8>(dptr as usize);
    Ok(unsafe { DmaAllocation::from_live_allocation(ptr, len, Some(device)) })
}

/// Coverage: borrow an externally allocated, permanently mapped device slab on `device`.
/// The caller owns the underlying device memory and keeps it mapped for the lifetime of this slab.
#[verifier::external_body]
pub(super) fn raw_adopt_device_slab(device: DeviceId, base_ptr: usize, len: usize) -> (r: Result<
    DmaAllocation,
    CudaError,
>)
    requires
        base_ptr != 0,
        len > 0,
        base_ptr + len <= usize::MAX,
    ensures
        r matches Ok(a) ==> a.well_formed() && a.total_len() == len && a.address() == base_ptr
            && a.device_spec() == Some(device),
{
    let _drv = set_device(device)?;
    if base_ptr == 0 || len == 0 || base_ptr.checked_add(len).is_none() {
        return Err(CudaError::INVALID_VALUE);
    }
    let ptr = ptr::without_provenance_mut::<u8>(base_ptr);
    Ok(unsafe { DmaAllocation::from_live_allocation(ptr, len, Some(device)) })
}

/// Coverage: a fresh page-locked allocation, initialized for CPU byte reads.
#[verifier::external_body]
pub(super) fn raw_alloc_host(len: usize) -> (r: Result<DmaAllocation, CudaError>)
    ensures
        r matches Ok(a) ==> a.well_formed() && a.total_len() == len && a.device_spec().is_none(),
{
    let drv = ensure_current_ctx()?;
    let mut ptr = ptr::null_mut();
    status(unsafe { (drv.cu_mem_host_alloc)(&mut ptr, len.max(1), 0) })?;
    unsafe {
        ptr.cast::<u8>().write_bytes(0, len);
    }
    Ok(unsafe { DmaAllocation::from_live_allocation(ptr.cast(), len, None) })
}

/// Coverage: pin the existing CPU byte range in place.
#[verifier::external_body]
pub(super) fn raw_host_register(ptr: *mut u8, len: usize) -> Result<RawHostRegGuard, CudaError>
    requires
        ptr.addr() + len <= usize::MAX,
{
    if len == 0 {
        return Err(CudaError::INVALID_VALUE);
    }
    let drv = ensure_current_ctx()?;
    status(unsafe { (drv.cu_mem_host_register)(ptr.cast(), len, HOST_REGISTER_PORTABLE) })?;
    Ok(RawHostRegGuard::new(ptr))
}

/// Precedence: non-blocking FIFO, independent of the legacy default stream.
#[verifier::external_body]
pub(super) fn raw_stream_create(device: DeviceId) -> Result<RawStreamGuard, CudaError> {
    let drv = set_device(device)?;
    let mut stream = ptr::null_mut();
    status(unsafe { (drv.cu_stream_create)(&mut stream, STREAM_NON_BLOCKING) })?;
    Ok(RawStreamGuard::new(stream.cast()))
}

/// Adopt a caller-owned non-null `CUstream` on `device` without taking destroy ownership.
#[verifier::external_body]
pub(super) fn raw_stream_adopt(device: DeviceId, raw_stream: usize) -> Result<
    RawStreamGuard,
    CudaError,
> {
    if raw_stream == 0 {
        return Err(CudaError::INVALID_VALUE);
    }
    let _drv = set_device(device)?;
    Ok(RawStreamGuard::new_borrowed(ptr::without_provenance_mut(raw_stream)))
}

#[verifier::external_body]
pub(super) fn raw_event_create(device: DeviceId) -> Result<RawEventGuard, CudaError> {
    let drv = set_device(device)?;
    let mut event = ptr::null_mut();
    status(unsafe { (drv.cu_event_create)(&mut event, EVENT_DISABLE_TIMING) })?;
    Ok(RawEventGuard::new(event.cast()))
}

#[verifier::external_body]
pub(super) fn raw_stream_destroy(device: DeviceId, guard: RawStreamGuard) -> Result<(), CudaError> {
    if !guard.is_owned() {
        let _ = guard.into_raw();
        return Ok(());
    }
    let drv = set_device(device)?;
    let raw = guard.into_raw();
    status(unsafe { (drv.cu_stream_destroy)(raw.cast()) })
}

#[verifier::external_body]
pub(super) fn raw_event_destroy(device: DeviceId, guard: RawEventGuard) -> Result<(), CudaError> {
    let drv = set_device(device)?;
    let raw = guard.into_raw();
    status(unsafe { (drv.cu_event_destroy)(raw.cast()) })
}

/// Precedence: capture exactly the work preceding this record.
#[verifier::external_body]
pub(super) fn raw_event_record(event: &CudaEvent, stream: &CudaStream) -> Result<(), CudaError> {
    let drv = set_device(stream.device)?;
    status(unsafe { (drv.cu_event_record)(event.raw.as_ptr().cast(), stream.raw.as_ptr().cast()) })
}

/// Precedence: order future stream work after the recording current at this call.
#[verifier::external_body]
pub(super) fn raw_stream_wait_event(stream: &CudaStream, event: &CudaEvent) -> Result<
    (),
    CudaError,
> {
    let drv = set_device(stream.device)?;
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
    let drv = set_device(event.device)?;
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
    let drv = set_device(stream.device)?;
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
    let drv = set_device(stream.device)?;
    if let (CudaPointerKind::Device(a), CudaPointerKind::Device(b)) = (
        src.memory.kind,
        dst.memory.kind,
    ) {
        if a != b {
            enable_peer_access(
                drv,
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
    let CudaPointerKind::Device(device) = buf.memory.kind else { unreachable!() };
    let drv = set_device(device)?;
    status(unsafe { (drv.cu_mem_free)(buf.memory.allocation.raw_parts().0.addr() as u64) })?;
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
    let drv = ensure_current_ctx()?;
    status(unsafe { (drv.cu_mem_free_host)(buf.memory.allocation.raw_parts().0.cast()) })?;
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
pub(super) fn raw_host_unregister(buf: &CudaHostRegistration<'_>) -> (r: Result<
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
    let drv = ensure_current_ctx()?;
    status(unsafe { (drv.cu_mem_host_unregister)(buf.guard.as_ptr().cast()) })?;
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
