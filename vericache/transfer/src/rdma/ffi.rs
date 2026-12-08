//! Native resource coverage, RC ordering, successful copy behavior and CQ observation.
use super::*;
use crate::context::DmaKeepAlive;
use std::collections::VecDeque;
use std::ffi::{c_char, c_int, c_void};
use std::ptr;
use std::sync::atomic::{AtomicPtr, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

const RTLD_LAZY: c_int = 1;
const RTLD_LOCAL: c_int = 0;
const GDR_FLUSH_TARGET_CURRENT_CTX: i32 = 0;
const GDR_FLUSH_SCOPE_TO_OWNER: i32 = 100;

unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

struct CudaFlushDriver {
    cu_device_get: unsafe extern "C" fn(*mut i32, i32) -> i32,
    cu_device_primary_ctx_retain: unsafe extern "C" fn(*mut *mut c_void, i32) -> i32,
    cu_device_primary_ctx_release: unsafe extern "C" fn(i32) -> i32,
    cu_ctx_push_current: unsafe extern "C" fn(*mut c_void) -> i32,
    cu_ctx_pop_current: unsafe extern "C" fn(*mut *mut c_void) -> i32,
    cu_flush_gdr_writes: Option<unsafe extern "C" fn(i32, i32) -> i32>,
}

// SAFETY: loaded CUDA driver function pointers are process-wide and thread-safe.
unsafe impl Send for CudaFlushDriver {}
// SAFETY: loaded CUDA driver function pointers are process-wide and thread-safe.
unsafe impl Sync for CudaFlushDriver {}

unsafe fn load_cuda_sym<T>(handle: *mut c_void, name: &[u8]) -> Option<T> {
    // SAFETY: caller ensures `handle` is from `dlopen` and `name` is NUL-terminated.
    let sym = unsafe { dlsym(handle, name.as_ptr().cast()) };
    if sym.is_null() {
        return None;
    }
    debug_assert_eq!(std::mem::size_of::<T>(), std::mem::size_of::<*mut c_void>());
    // SAFETY: `T` is a C function pointer matching the dlsym address.
    Some(unsafe { std::mem::transmute_copy(&sym) })
}

static CUDA_FLUSH_DRIVER: OnceLock<Result<CudaFlushDriver, i32>> = OnceLock::new();

fn cuda_flush_driver() -> Result<&'static CudaFlushDriver, RdmaError> {
    CUDA_FLUSH_DRIVER
        .get_or_init(|| {
            let candidates = [b"libcuda.so.1\0".as_slice(), b"libcuda.so\0".as_slice()];
            let mut handle = ptr::null_mut();
            for lib in candidates {
                // SAFETY: `lib` is a static NUL-terminated C string.
                handle = unsafe { dlopen(lib.as_ptr().cast(), RTLD_LAZY | RTLD_LOCAL) };
                if !handle.is_null() {
                    break;
                }
            }
            if handle.is_null() {
                return Err(95);
            }
            // SAFETY: all symbol names are NUL-terminated static byte literals.
            unsafe {
                let cu_init: unsafe extern "C" fn(u32) -> i32 =
                    load_cuda_sym(handle, b"cuInit\0").ok_or(95)?;
                if cu_init(0) != 0 {
                    return Err(5);
                }
                Ok(CudaFlushDriver {
                    cu_device_get: load_cuda_sym(handle, b"cuDeviceGet\0").ok_or(95)?,
                    cu_device_primary_ctx_retain: load_cuda_sym(
                        handle,
                        b"cuDevicePrimaryCtxRetain\0",
                    )
                    .ok_or(95)?,
                    cu_device_primary_ctx_release: load_cuda_sym(
                        handle,
                        b"cuDevicePrimaryCtxRelease_v2\0",
                    )
                    .or_else(|| load_cuda_sym(handle, b"cuDevicePrimaryCtxRelease\0"))
                    .ok_or(95)?,
                    cu_ctx_push_current: load_cuda_sym(handle, b"cuCtxPushCurrent_v2\0")
                        .ok_or(95)?,
                    cu_ctx_pop_current: load_cuda_sym(handle, b"cuCtxPopCurrent_v2\0").ok_or(95)?,
                    cu_flush_gdr_writes: load_cuda_sym(handle, b"cuFlushGPUDirectRDMAWrites\0"),
                })
            }
        })
        .as_ref()
        .map_err(|code| RdmaError(*code))
}

struct PrimaryCtxPushGuard {
    drv: &'static CudaFlushDriver,
    cu_dev: i32,
    pushed: bool,
}

impl Drop for PrimaryCtxPushGuard {
    fn drop(&mut self) {
        if self.pushed {
            let mut popped = ptr::null_mut();
            // SAFETY: balances the preceding `cuCtxPushCurrent_v2`.
            let _ = unsafe { (self.drv.cu_ctx_pop_current)(&mut popped) };
        }
        // SAFETY: balances the preceding `cuDevicePrimaryCtxRetain`.
        let _ = unsafe { (self.drv.cu_device_primary_ctx_release)(self.cu_dev) };
    }
}

#[cfg_attr(not(verus_only), link(name = "ibverbs"))]
unsafe extern "C" {
    fn ibv_get_device_list(n: *mut i32) -> *mut *mut u8;
    fn ibv_free_device_list(p: *mut *mut u8);
    fn ibv_open_device(p: *mut u8) -> *mut u8;
    fn ibv_close_device(p: *mut u8) -> i32;
    fn ibv_alloc_pd(p: *mut u8) -> *mut u8;
    fn ibv_dealloc_pd(p: *mut u8) -> i32;
    fn vc_create_cq(ctx: *mut u8, depth: i32) -> *mut u8;
    fn vc_destroy_cq(p: *mut u8) -> i32;
    fn ibv_dereg_mr(p: *mut u8) -> i32;
    fn ibv_destroy_qp(p: *mut u8) -> i32;
    fn vc_gid(ctx: *mut u8, port: u8, index: i32, gid: *mut u8) -> i32;
    fn vc_device_at(list: *mut *mut u8, index: u32) -> *mut u8;
    fn vc_device_name(ctx: *mut u8) -> *const std::ffi::c_char;
    fn vc_device_attr(
        ctx: *mut u8,
        supported: *mut i32,
        depth: *mut u32,
        sge: *mut u32,
        sge_rd: *mut u32,
        responder: *mut u8,
        initiator: *mut u8,
    ) -> i32;
    fn vc_port(
        ctx: *mut u8,
        port: u8,
        lid: *mut u16,
        mtu: *mut u8,
        state: *mut u8,
        ethernet: *mut u8,
    ) -> i32;
    fn vc_register(pd: *mut u8, addr: *mut u8, len: usize, write: i32, bind: i32) -> *mut u8;
    fn vc_lkey(mr: *mut u8) -> u32;
    fn vc_alloc_window(pd: *mut u8) -> *mut u8;
    fn vc_rkey(mw: *mut u8) -> u32;
    fn vc_dealloc_window(mw: *mut u8) -> i32;
    fn vc_create_qp(pd: *mut u8, cq: *mut u8, depth: u32, sge: u32) -> *mut u8;
    fn vc_qpn(qp: *mut u8) -> u32;
    fn vc_init(qp: *mut u8, port: u8) -> i32;
    fn vc_rtr(
        qp: *mut u8,
        port: u8,
        qpn: u32,
        psn: u32,
        lid: u16,
        mtu: u8,
        global: u8,
        index: u8,
        gid: *const u8,
        responder: u8,
    ) -> i32;
    fn vc_rts(qp: *mut u8, psn: u32, initiator: u8) -> i32;
    fn vc_error(qp: *mut u8) -> i32;
    fn vc_reset(qp: *mut u8) -> i32;
    fn vc_bind(
        qp: *mut u8,
        mw: *mut u8,
        mr: *mut u8,
        addr: u64,
        len: u64,
        rkey: u32,
        write: i32,
        id: u64,
    ) -> i32;
    fn vc_invalidate(qp: *mut u8, rkey: u32, id: u64) -> i32;
    fn vc_bind_batch(qp: *mut u8, reqs: *const BindDesc, count: usize, posted: *mut usize) -> i32;
    fn vc_invalidate_batch(
        qp: *mut u8,
        reqs: *const InvalidateDesc,
        count: usize,
        posted: *mut usize,
    ) -> i32;
    fn vc_transfer(
        qp: *mut u8,
        local: u64,
        len: u32,
        lkey: u32,
        remote: u64,
        rkey: u32,
        read: i32,
        fence: i32,
        id: u64,
    ) -> i32;
    fn vc_transfer_sg(qp: *mut u8, d: *const WrDesc, sges: *const Sge) -> i32;
    fn vc_post_batch(
        qp: *mut u8,
        reqs: *const WrDesc,
        count: usize,
        sges: *const Sge,
        total: usize,
        posted: *mut usize,
    ) -> i32;
    fn vc_poll(cq: *mut u8, id: *mut u64, status: *mut i32, kind: *mut WorkKind) -> i32;
    fn vc_poll_batch(cq: *mut u8, max: i32) -> i32;
    fn vc_take_batch(cq: *mut u8, out: *mut RawCompletion, count: i32);
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Sge {
    addr: u64,
    len: u32,
    lkey: u32,
}

impl Sge {
    fn from_slice(s: &MemoryRegionSlice) -> Self {
        Self {
            addr: s.addr,
            len: s.len as u32,
            lkey: s.mr.lkey,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct WrDesc {
    id: u64,
    remote: u64,
    rkey: u32,
    num_sge: u32,
    read: u8,
    fence: u8,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct BindDesc {
    pub mw: *mut u8,
    pub mr: *mut u8,
    pub addr: u64,
    pub len: u64,
    pub id: u64,
    pub rkey: u32,
    pub write: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct InvalidateDesc {
    pub id: u64,
    pub rkey: u32,
}

impl WrDesc {
    fn new(cap: &RemoteCapability, id: u64, count: u32, read: bool, fence: bool) -> Self {
        let (addr, _, rkey) = cap.wire_fields();
        Self {
            id,
            remote: addr,
            rkey,
            num_sge: count,
            read: read as u8,
            fence: fence as u8,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RawCompletion {
    id: u64,
    status: i32,
    kind: WorkKind,
}

impl Default for RawCompletion {
    fn default() -> Self {
        Self {
            id: 0,
            status: 0,
            kind: WorkKind::Data,
        }
    }
}

// Stage the ABI descriptors inline on the common path, spilling only larger lists.
struct Scratch<T, const N: usize> {
    inline: [T; N],
    overflow: Vec<T>,
}
impl<T: Default + Copy, const N: usize> Scratch<T, N> {
    fn new() -> Self {
        Self {
            inline: [T::default(); N],
            overflow: Vec::new(),
        }
    }
    fn buffer(&mut self, n: usize) -> Result<&mut [T], RdmaError> {
        if n <= N {
            return Ok(&mut self.inline[..n]);
        }
        self.overflow
            .try_reserve_exact(n)
            .map_err(|_| RdmaError(12))?;
        self.overflow.resize(n, T::default());
        Ok(&mut self.overflow)
    }
}

fn encode_sges(
    out: &mut [Sge],
    slices: &[MemoryRegionSlice],
    remote: &RemoteCapability,
) -> Result<(), RdmaError> {
    let mut total = 0u64;
    for (dst, src) in out.iter_mut().zip(slices) {
        if src.len == 0 || src.len > MAX_RDMA_MSG_LEN {
            return Err(RdmaError(22));
        }
        total = total.checked_add(src.len).ok_or(RdmaError(22))?;
        if total > MAX_RDMA_MSG_LEN {
            return Err(RdmaError(22));
        }
        *dst = Sge::from_slice(src);
    }
    if slices.is_empty() || total != remote.wire_fields().1 {
        return Err(RdmaError(22));
    }
    Ok(())
}

fn destroy_atomic_ptr(slot: &AtomicPtr<u8>, destroy: unsafe extern "C" fn(*mut u8) -> i32) {
    let raw = slot.swap(ptr::null_mut(), Ordering::AcqRel);
    if !raw.is_null() {
        // SAFETY: `raw` is non-null, owned exclusively by this guard, and has not been destroyed.
        let _ = unsafe { destroy(raw) };
    }
}

fn bind_descriptor(q: &QueuePair, req: &BindBatchRequest) -> Result<BindDesc, RdmaError> {
    let mw = req.window;
    let mr = req.slice.mr;
    let write = req.prepared.access == RemoteAccess::ReadWrite;
    if req.slice.addr != mw.addr
        || req.slice.len != mw.len
        || mw.len == 0
        || !mr.flags.mw_bind
        || (write && !mr.flags.local_write)
        || mr.pd.raw.as_ptr() != q.connection.pd.raw.as_ptr()
        || mw.pd.raw.as_ptr() != mr.pd.raw.as_ptr()
    {
        return Err(RdmaError(22));
    }
    Ok(BindDesc {
        mw: mw.raw.as_ptr(),
        mr: mr.raw.as_ptr(),
        addr: mw.addr,
        len: mw.len,
        id: req.prepared.wr_id,
        rkey: mw.rkey,
        write: i32::from(write),
    })
}

struct RawDeviceCtxInner {
    raw: AtomicPtr<u8>,
}

// SAFETY: ibverbs device context handles are thread-safe to retain and close across threads.
unsafe impl Send for RawDeviceCtxInner {}
// SAFETY: ibverbs device context handles are thread-safe for concurrent child operations.
unsafe impl Sync for RawDeviceCtxInner {}

impl Drop for RawDeviceCtxInner {
    fn drop(&mut self) {
        destroy_atomic_ptr(&self.raw, ibv_close_device);
    }
}

struct RawPdInner {
    raw: AtomicPtr<u8>,
    _ctx: RawDeviceCtxGuard,
}

// SAFETY: ibverbs PD handles are thread-safe to retain, share across MRs/MWs/QPs, and deallocate.
unsafe impl Send for RawPdInner {}
// SAFETY: ibverbs PD handles are thread-safe for concurrent resource registration and lookup.
unsafe impl Sync for RawPdInner {}

impl Drop for RawPdInner {
    fn drop(&mut self) {
        destroy_atomic_ptr(&self.raw, ibv_dealloc_pd);
    }
}

struct RawCqInner {
    raw: AtomicPtr<u8>,
    failures: Mutex<VecDeque<(u64, i32)>>,
    _ctx: RawDeviceCtxGuard,
}

// SAFETY: ibverbs CQ handles are thread-safe, and pending local failures are guarded by `Mutex`.
unsafe impl Send for RawCqInner {}
// SAFETY: ibverbs CQ handles and mutex-protected failure queue are safe to share across threads.
unsafe impl Sync for RawCqInner {}

impl Drop for RawCqInner {
    fn drop(&mut self) {
        destroy_atomic_ptr(&self.raw, vc_destroy_cq);
    }
}

struct RawQpInner {
    raw: AtomicPtr<u8>,
    _pd: RawPdGuard,
    _cq: RawCqGuard,
}

// SAFETY: ibverbs QP handles are thread-safe and retain owning PD and CQ guards until drop.
unsafe impl Send for RawQpInner {}
// SAFETY: ibverbs QP handles are thread-safe and retain owning PD and CQ guards until drop.
unsafe impl Sync for RawQpInner {}

impl Drop for RawQpInner {
    fn drop(&mut self) {
        destroy_atomic_ptr(&self.raw, ibv_destroy_qp);
    }
}

struct RawMrInner {
    raw: AtomicPtr<u8>,
    _pd: RawPdGuard,
    _backing: Option<DmaKeepAlive>,
}

// SAFETY: ibverbs MR handles are thread-safe and keep PD and backing memory alive until after `ibv_dereg_mr`.
unsafe impl Send for RawMrInner {}
// SAFETY: ibverbs MR handles are thread-safe and keep PD and backing memory alive until after `ibv_dereg_mr`.
unsafe impl Sync for RawMrInner {}

impl Drop for RawMrInner {
    fn drop(&mut self) {
        // Deregister before `_pd` and `_backing` fields are dropped.
        destroy_atomic_ptr(&self.raw, ibv_dereg_mr);
    }
}

struct RawMwInner {
    raw: AtomicPtr<u8>,
    _pd: RawPdGuard,
}

// SAFETY: ibverbs MW handles are thread-safe and retain owning PD until after `ibv_dealloc_mw`.
unsafe impl Send for RawMwInner {}
// SAFETY: ibverbs MW handles are thread-safe and retain owning PD until after `ibv_dealloc_mw`.
unsafe impl Sync for RawMwInner {}

impl Drop for RawMwInner {
    fn drop(&mut self) {
        destroy_atomic_ptr(&self.raw, vc_dealloc_window);
    }
}

verus! {

#[verifier::external_body]
pub(super) struct RawDeviceCtxGuard(Arc<RawDeviceCtxInner>);

impl Clone for RawDeviceCtxGuard {
    #[verifier::external_body]
    fn clone(&self) -> Self {
        Self(Arc::clone(&self.0))
    }
}

impl RawDeviceCtxGuard {
    #[verifier::external_body]
    pub(super) fn new(raw: *mut u8) -> Self {
        Self(Arc::new(RawDeviceCtxInner { raw: AtomicPtr::new(raw) }))
    }

    #[verifier::external_body]
    pub(super) fn as_ptr(&self) -> *mut u8 {
        self.0.raw.load(Ordering::Acquire)
    }

    #[verifier::external_body]
    pub(super) fn clone_guard(&self) -> Self {
        Self(Arc::clone(&self.0))
    }

    #[verifier::external_body]
    pub(super) fn close(self) -> Result<(), RdmaError> {
        let inner = Arc::try_unwrap(self.0).map_err(|_| RdmaError(16))?;
        let raw = inner.raw.load(Ordering::Acquire);
        if !raw.is_null() {
            // SAFETY: `raw` is the sole remaining reference to an open ibverbs context.
            status(unsafe { ibv_close_device(raw) })?;
            inner.raw.store(ptr::null_mut(), Ordering::Release);
        }
        Ok(())
    }
}

#[verifier::external_body]
pub(super) struct RawPdGuard(Arc<RawPdInner>);

impl Clone for RawPdGuard {
    #[verifier::external_body]
    fn clone(&self) -> Self {
        Self(Arc::clone(&self.0))
    }
}

impl RawPdGuard {
    #[verifier::external_body]
    pub(super) fn new(raw: *mut u8, ctx: RawDeviceCtxGuard) -> Self {
        Self(Arc::new(RawPdInner { raw: AtomicPtr::new(raw), _ctx: ctx }))
    }

    #[verifier::external_body]
    pub(super) fn as_ptr(&self) -> *mut u8 {
        self.0.raw.load(Ordering::Acquire)
    }

    #[verifier::external_body]
    pub(super) fn clone_guard(&self) -> Self {
        Self(Arc::clone(&self.0))
    }

    #[verifier::external_body]
    pub(super) fn destroy(self) -> Result<(), RdmaError> {
        let inner = Arc::try_unwrap(self.0).map_err(|_| RdmaError(16))?;
        let raw = inner.raw.load(Ordering::Acquire);
        if !raw.is_null() {
            // SAFETY: `raw` is the sole remaining reference to this ibverbs PD.
            status(unsafe { ibv_dealloc_pd(raw) })?;
            inner.raw.store(ptr::null_mut(), Ordering::Release);
        }
        Ok(())
    }
}

#[verifier::external_body]
pub(super) struct RawCqGuard(Arc<RawCqInner>);

impl Clone for RawCqGuard {
    #[verifier::external_body]
    fn clone(&self) -> Self {
        Self(Arc::clone(&self.0))
    }
}

impl RawCqGuard {
    #[verifier::external_body]
    pub(super) fn new(raw: *mut u8, ctx: RawDeviceCtxGuard) -> Self {
        Self(
            Arc::new(
                RawCqInner {
                    raw: AtomicPtr::new(raw),
                    failures: Mutex::new(VecDeque::new()),
                    _ctx: ctx,
                },
            ),
        )
    }

    #[verifier::external_body]
    pub(super) fn as_ptr(&self) -> *mut u8 {
        self.0.raw.load(Ordering::Acquire)
    }

    #[verifier::external_body]
    pub(super) fn clone_guard(&self) -> Self {
        Self(Arc::clone(&self.0))
    }

    #[verifier::external_body]
    fn push_failures(&self, requests: &[BindBatchRequest], posted: usize, status: i32) {
        let mut failures = self.0.failures.lock().unwrap_or_else(|e| e.into_inner());
        failures.reserve(requests.len().saturating_sub(posted));
        failures.extend(
            requests[posted..].iter().map(|req| (req.prepared.wr_id, -status.saturating_abs())),
        );
    }

    #[verifier::external_body]
    fn drain_failures(&self, max_entries: usize) -> Result<Vec<(u64, i32)>, RdmaError> {
        let mut failures = self.0.failures.lock().unwrap_or_else(|e| e.into_inner());
        if failures.is_empty() {
            return Ok(Vec::new());
        }
        let n = max_entries.min(failures.len());
        let mut out = Vec::new();
        out.try_reserve_exact(n).map_err(|_| RdmaError(12))?;
        out.extend(failures.drain(..n));
        Ok(out)
    }

    #[verifier::external_body]
    fn pop_failure(&self) -> Option<(u64, i32)> {
        self.0.failures.lock().unwrap_or_else(|e| e.into_inner()).pop_front()
    }

    #[verifier::external_body]
    pub(super) fn destroy(self) -> Result<(), RdmaError> {
        let inner = Arc::try_unwrap(self.0).map_err(|_| RdmaError(16))?;
        let raw = inner.raw.load(Ordering::Acquire);
        if !raw.is_null() {
            // SAFETY: `raw` is the sole remaining reference to this CQ.
            status(unsafe { vc_destroy_cq(raw) })?;
            inner.raw.store(ptr::null_mut(), Ordering::Release);
        }
        Ok(())
    }
}

#[verifier::external_body]
pub(super) struct RawQpGuard(Arc<RawQpInner>);

impl RawQpGuard {
    #[verifier::external_body]
    pub(super) fn new(raw: *mut u8, pd: RawPdGuard, cq: RawCqGuard) -> Self {
        Self(Arc::new(RawQpInner { raw: AtomicPtr::new(raw), _pd: pd, _cq: cq }))
    }

    #[verifier::external_body]
    pub(super) fn as_ptr(&self) -> *mut u8 {
        self.0.raw.load(Ordering::Acquire)
    }

    #[verifier::external_body]
    pub(super) fn clone_guard(&self) -> Self {
        Self(Arc::clone(&self.0))
    }

    #[verifier::external_body]
    pub(super) fn destroy(&self) -> Result<(), RdmaError> {
        let raw = self.0.raw.load(Ordering::Acquire);
        if !raw.is_null() {
            // SAFETY: `raw` is a live QP handle owned by this guard.
            status(unsafe { ibv_destroy_qp(raw) })?;
            self.0.raw.store(ptr::null_mut(), Ordering::Release);
        }
        Ok(())
    }
}

#[verifier::external_body]
pub(super) struct RawMrGuard(Arc<RawMrInner>);

impl RawMrGuard {
    #[verifier::external_body]
    pub(super) fn new(raw: *mut u8, pd: RawPdGuard, backing: Option<DmaKeepAlive>) -> Self {
        Self(Arc::new(RawMrInner { raw: AtomicPtr::new(raw), _pd: pd, _backing: backing }))
    }

    #[verifier::external_body]
    pub(super) fn as_ptr(&self) -> *mut u8 {
        self.0.raw.load(Ordering::Acquire)
    }

    #[verifier::external_body]
    pub(super) fn clone_guard(&self) -> Self {
        Self(Arc::clone(&self.0))
    }

    #[verifier::external_body]
    pub(super) fn disarm(&self) {
        self.0.raw.store(ptr::null_mut(), Ordering::Release);
    }
}

#[verifier::external_body]
pub(super) struct RawMwGuard(Arc<RawMwInner>);

impl RawMwGuard {
    #[verifier::external_body]
    pub(super) fn new(raw: *mut u8, pd: RawPdGuard) -> Self {
        Self(Arc::new(RawMwInner { raw: AtomicPtr::new(raw), _pd: pd }))
    }

    #[verifier::external_body]
    pub(super) fn as_ptr(&self) -> *mut u8 {
        self.0.raw.load(Ordering::Acquire)
    }

    #[verifier::external_body]
    pub(super) fn clone_guard(&self) -> Self {
        Self(Arc::clone(&self.0))
    }

    #[verifier::external_body]
    pub(super) fn disarm(&self) {
        self.0.raw.store(ptr::null_mut(), Ordering::Release);
    }
}

fn status(code: i32) -> Result<(), RdmaError> {
    if code == 0 {
        Ok(())
    } else {
        Err(RdmaError(code))
    }
}

#[verifier::external_body]
fn checked<T>(p: *mut T) -> Result<*mut T, RdmaError> {
    if p.is_null() {
        Err(RdmaError(std::io::Error::last_os_error().raw_os_error().unwrap_or(5)))
    } else {
        Ok(p)
    }
}

#[verifier::external_body]
pub(super) fn device_count() -> Result<u32, RdmaError> {
    let mut n = 0;
    let list = checked(unsafe { ibv_get_device_list(&mut n) })?;
    unsafe {
        ibv_free_device_list(list);
    }
    Ok(n as u32)
}

#[verifier::external_body]
pub(super) fn open(index: u32) -> Result<RawDeviceCtxGuard, RdmaError> {
    let mut n = 0;
    let list = checked(unsafe { ibv_get_device_list(&mut n) })?;
    let result = if index < n as u32 {
        checked(unsafe { ibv_open_device(vc_device_at(list, index)) }).map(RawDeviceCtxGuard::new)
    } else {
        Err(RdmaError(19))
    };
    unsafe {
        ibv_free_device_list(list);
    }
    result
}

#[verifier::external_body]
pub(super) fn device_name(ctx: *mut u8) -> String {
    let name = unsafe { std::ffi::CStr::from_ptr(vc_device_name(ctx)) };
    name.to_string_lossy().into_owned()
}

#[verifier::external_body]
pub(super) fn attributes(ctx: *mut u8) -> Result<DeviceAttributes, RdmaError> {
    let (mut supported, mut depth, mut sge, mut sge_rd, mut responder, mut initiator) = (
        0,
        0,
        0,
        0,
        0,
        0,
    );
    status(
        unsafe {
            vc_device_attr(
                ctx,
                &mut supported,
                &mut depth,
                &mut sge,
                &mut sge_rd,
                &mut responder,
                &mut initiator,
            )
        },
    )?;
    Ok(
        DeviceAttributes {
            supports_type_2: supported != 0,
            max_qp_wr: depth,
            max_send_sge: sge,
            max_read_sge: sge_rd,
            max_qp_rd_atomic: responder,
            max_qp_init_rd_atomic: initiator,
        },
    )
}

#[verifier::external_body]
pub(super) fn port(ctx: *mut u8, p: u8, index: u8) -> Result<(u16, u8, bool, [u8; 16]), RdmaError> {
    let (mut lid, mut mtu, mut state, mut ethernet) = (0, 0, 0, 0);
    status(unsafe { vc_port(ctx, p, &mut lid, &mut mtu, &mut state, &mut ethernet) })?;
    if state != 4 {
        return Err(RdmaError(100));
    }
    let mut gid = [0u8;16];
    if ethernet != 0 {
        status(unsafe { vc_gid(ctx, p, index as i32, gid.as_mut_ptr()) })?;
    }
    Ok((lid, mtu, ethernet != 0, gid))
}

#[verifier::external_body]
pub(super) fn raw_flush_gdr_writes(device: i32) -> Result<(), RdmaError> {
    if device < 0 {
        return Err(RdmaError(22));
    }
    let drv = cuda_flush_driver()?;
    let mut cu_dev = 0i32;
    // SAFETY: `cu_dev` is valid out-pointer and `drv.cu_device_get` was loaded from libcuda.
    if unsafe { (drv.cu_device_get)(&mut cu_dev, device) } != 0 {
        return Err(RdmaError(22));
    }
    let mut ctx = ptr::null_mut();
    // SAFETY: `cu_dev` is a valid CUDA device handle.
    if unsafe { (drv.cu_device_primary_ctx_retain)(&mut ctx, cu_dev) } != 0 {
        return Err(RdmaError(5));
    }
    let mut guard = PrimaryCtxPushGuard { drv, cu_dev, pushed: false };
    // SAFETY: `ctx` is a retained primary context for `cu_dev`.
    if unsafe { (drv.cu_ctx_push_current)(ctx) } != 0 {
        return Err(RdmaError(5));
    }
    guard.pushed = true;
    let Some(flush_fn) = drv.cu_flush_gdr_writes else {
        return Err(RdmaError(95));
    };
    // SAFETY: `flush_fn` operates on the pushed CUDA primary context.
    if unsafe { flush_fn(GDR_FLUSH_TARGET_CURRENT_CTX, GDR_FLUSH_SCOPE_TO_OWNER) } != 0 {
        return Err(RdmaError(95));
    }
    Ok(())
}

#[verifier::external_body]
pub(super) fn register(
    pd: &RawPdGuard,
    ptr: *mut u8,
    len: usize,
    flags: AccessFlags,
    backing: Option<DmaKeepAlive>,
) -> Result<(RawMrGuard, u32), RdmaError> {
    let mr = checked(
    // SAFETY: `pd` is live and `ptr..ptr+len` stays alive via `backing` until after deregistration.
    unsafe { vc_register(pd.as_ptr(), ptr, len, flags.local_write as i32, flags.mw_bind as i32) })?;
    // SAFETY: `mr` is a valid newly registered `ibv_mr`.
    let lkey = unsafe { vc_lkey(mr) };
    Ok((RawMrGuard::new(mr, pd.clone(), backing), lkey))
}

#[verifier::external_body]
pub(super) fn raw_deregister_memory(m: &MemoryRegion) -> (r: Result<
    Tracked<CompletedAccess>,
    RdmaError,
>)
    ensures
        r matches Ok(w) ==> w@.access() == dereg_slab_access(
            m.node(),
            m.space(),
            m.num_slots() as nat,
        ) && w@.effect() == (if m.num_slots() == 1 {
            identity_effect(m.slot_loc(0))
        } else {
            identity_effect_slab()
        }),
{
    let raw = m.raw.as_ptr();
    if raw.is_null() {
        return Err(RdmaError(22));
    }
    // SAFETY: `raw` is a live `ibv_mr` pointer; `m` still retains `_backing` and `_pd`.

    status(unsafe { ibv_dereg_mr(raw) })?;
    m.raw.disarm();
    Ok(
        unsafe {
            CompletedAccess::from_completed_access(
                Ghost(dereg_slab_access(m.node(), m.space(), m.num_slots() as nat)),
                Ghost(
                    if m.num_slots() == 1 {
                        identity_effect(m.slot_loc(0))
                    } else {
                        identity_effect_slab()
                    },
                ),
            )
        },
    )
}

#[verifier::external_body]
pub(super) fn alloc_window(pd: &RawPdGuard) -> Result<(RawMwGuard, u32), RdmaError> {
    // SAFETY: `pd` is a live protection domain handle.
    let mw = checked(unsafe { vc_alloc_window(pd.as_ptr()) })?;
    // SAFETY: `mw` is a valid newly allocated `ibv_mw`.
    let rkey = unsafe { vc_rkey(mw) };
    Ok((RawMwGuard::new(mw, pd.clone()), rkey))
}

#[verifier::external_body]
pub(super) fn create_cq(ctx: &RawDeviceCtxGuard, depth: i32) -> Result<RawCqGuard, RdmaError> {
    // SAFETY: `ctx` is a live ibverbs device context.
    checked(unsafe { vc_create_cq(ctx.as_ptr(), depth) }).map(
        |raw| RawCqGuard::new(raw, ctx.clone()),
    )
}

#[verifier::external_body]
pub(super) fn create_qp(pd: &RawPdGuard, cq: &RawCqGuard, config: QueuePairConfig) -> Result<
    (RawQpGuard, u32),
    RdmaError,
> {
    // SAFETY: `pd` and `cq` are live handles on the same device context.
    let qp = checked(
        unsafe { vc_create_qp(pd.as_ptr(), cq.as_ptr(), config.send_depth, config.max_send_sge) },
    )?;
    // SAFETY: `qp` is a valid newly created `ibv_qp`.
    let qpn = unsafe { vc_qpn(qp) };
    Ok((RawQpGuard::new(qp, pd.clone(), cq.clone()), qpn))
}

#[verifier::external_body]
pub(super) fn connect(qp: &UnconnectedQueuePair, peer: QueuePairEndpoint) -> Result<(), RdmaError> {
    let raw = qp.raw.as_ptr();
    let (number, peer_psn, lid, gid, mtu, resources) = peer.components();
    let initiator = qp.config.max_rd_atomic.min(resources);
    status(unsafe { vc_init(raw, qp.port) })?;
    status(
        unsafe {
            vc_rtr(
                raw,
                qp.port,
                number,
                peer_psn,
                lid,
                qp.endpoint.components().4.min(mtu),
                qp.global as u8,
                qp.gid_index,
                gid.as_ptr(),
                qp.config.max_dest_rd_atomic,
            )
        },
    )?;
    status(unsafe { vc_rts(raw, qp.endpoint.components().1, initiator) })
}

#[verifier::external_body]
pub(super) fn reconnect(qp: &UnconnectedQueuePair, psn: u32, peer: QueuePairEndpoint) -> Result<
    (),
    RdmaError,
> {
    let raw = qp.raw.as_ptr();
    let (number, peer_psn, lid, gid, mtu, resources) = peer.components();
    let initiator = qp.config.max_rd_atomic.min(resources);
    status(unsafe { vc_init(raw, qp.port) })?;
    status(
        unsafe {
            vc_rtr(
                raw,
                qp.port,
                number,
                peer_psn,
                lid,
                qp.endpoint.components().4.min(mtu),
                qp.global as u8,
                qp.gid_index,
                gid.as_ptr(),
                qp.config.max_dest_rd_atomic,
            )
        },
    )?;
    status(unsafe { vc_rts(raw, psn, initiator) })
}

#[verifier::external_body]
pub(super) fn bind(
    q: *mut u8,
    mw: *mut u8,
    mr: *mut u8,
    addr: u64,
    len: u64,
    rkey: u32,
    access: RemoteAccess,
    id: u64,
) -> Result<(), RdmaError> {
    status(
        unsafe { vc_bind(q, mw, mr, addr, len, rkey, (access == RemoteAccess::ReadWrite) as i32, id)
        },
    )
}

#[verifier::external_body]
pub(super) fn invalidate(q: *mut u8, rkey: u32, id: u64) -> Result<(), RdmaError> {
    status(unsafe { vc_invalidate(q, rkey, id) })
}

/// Post the prepared binds. Each reservation in the unposted suffix gets
/// one local failure notification so it can use the normal bind rollback.
#[verifier::external_body]
pub(super) fn bind_batch(
    q: &QueuePair,
    cq: &CompletionQueue,
    requests: &[BindBatchRequest],
) -> (out: (usize, Option<RdmaError>))
    ensures
        out.0 <= requests.len(),
        out.1.is_none() ==> out.0 == requests.len(),
{
    let mut posted = 0;
    let mut scratch = Scratch::<BindDesc, 32>::new();
    let status = match scratch.buffer(requests.len()) {
        Ok(descs) => {
            let mut valid = true;
            for (req, desc) in requests.iter().zip(descs.iter_mut()) {
                match bind_descriptor(q, req) {
                    Ok(d) => *desc = d,
                    Err(_) => {
                        valid = false;
                        break;
                    },
                }
            }
            if valid {
                // SAFETY: all descriptors were validated above and `q` is a live QP.
                unsafe {
                    vc_bind_batch(
                        q.connection.raw.as_ptr(),
                        descs.as_ptr(),
                        descs.len(),
                        &mut posted,
                    )
                }
            } else {
                22
            }
        },
        Err(e) => e.0,
    };
    cq.raw.push_failures(requests, posted, status);
    (
        posted,
        if status == 0 {
            None
        } else {
            Some(RdmaError(status))
        },
    )
}

/// Exactly the returned prefix was enqueued in the supplied order.
#[verifier::external_body]
pub(super) fn invalidate_batch(q: &QueuePair, requests: &[InvalidateRequest]) -> (out: (
    usize,
    Option<RdmaError>,
))
    ensures
        out.0 <= requests.len(),
        out.1.is_none() ==> out.0 == requests.len(),
{
    let mut scratch = Scratch::<InvalidateDesc, 32>::new();
    let descs = match scratch.buffer(requests.len()) {
        Ok(descs) => descs,
        Err(e) => return (0, Some(e)),
    };
    for (request, desc) in requests.iter().zip(descs.iter_mut()) {
        if request.window.pd.raw.as_ptr() != q.connection.pd.raw.as_ptr() {
            return (0, Some(RdmaError(22)));
        }
        *desc = InvalidateDesc { id: request.wr_id, rkey: request.window.rkey };
    }
    let mut posted = 0;
    let rc = unsafe {
        vc_invalidate_batch(q.connection.raw.as_ptr(), descs.as_ptr(), descs.len(), &mut posted)
    };
    (posted, status(rc).err())
}

pub(super) fn bound_capability(
    addr: u64,
    len: u64,
    rkey: u32,
    slot: Ghost<SlotRef>,
    access: Ghost<RemoteAccess>,
    share: Ghost<Option<TransferShare>>,
) -> (cap: RemoteCapability)
    requires
        addr + len <= u64::MAX,
        len > 0,
        slot@.well_formed(),
        len == slot@.sub_len,
    ensures
        cap.well_formed(),
        cap.descriptor() == (addr, len, rkey),
        cap.slot_ref() == slot@,
        cap.access() == access@,
        cap.share() == share@,
{
    unsafe { RemoteCapability::from_bound_window(addr, len, rkey, slot, access, share) }
}

/// The signaled WR copies exactly this SGE. A fence waits for preceding RC reads.
#[verifier::external_body]
pub(super) fn transfer(
    q: &QueuePair,
    local: &MemoryRegionSlice,
    remote: &RemoteCapability,
    id: u64,
    read: bool,
    fence: bool,
) -> (r: Result<Tracked<PostedTransfer>, RdmaError>)
    requires
        local.len == remote.descriptor().1,
        local.len <= MAX_RDMA_MSG_LEN,
        local.well_formed(),
        remote.well_formed(),
    ensures
        r matches Ok(w) ==> w@.access == transfer_access(read, local.slot_ref(), remote.slot_ref())
            && w@.effect == (if read {
            copy_effect(remote.slot_ref(), local.slot_ref())
        } else {
            copy_effect(local.slot_ref(), remote.slot_ref())
        }) && w@.after == (if fence {
            q.reads()
        } else {
            ISet::empty()
        }),
{
    let (addr, _, rkey) = remote.wire_fields();
    status(
        unsafe {
            vc_transfer(
                q.connection.raw.as_ptr(),
                local.addr,
                local.len as u32,
                local.mr.lkey,
                addr,
                rkey,
                read as i32,
                fence as i32,
                id,
            )
        },
    )?;
    Ok(
        Tracked(
            PostedTransfer {
                access: transfer_access(read, local.slot_ref(), remote.slot_ref()),
                effect: if read {
                    copy_effect(remote.slot_ref(), local.slot_ref())
                } else {
                    copy_effect(local.slot_ref(), remote.slot_ref())
                },
                after: if fence {
                    q.reads()
                } else {
                    ISet::empty()
                },
            },
        ),
    )
}

/// Coverage and ordering of one signaled scatter/gather WR.
#[verifier::external_body]
pub(super) fn transfer_sg(
    q: &QueuePair,
    locals: &[MemoryRegionSlice],
    remote: &RemoteCapability,
    id: u64,
    read: bool,
    fence: bool,
) -> (r: Result<Tracked<PostedTransfer>, RdmaError>)
    requires
        q.valid_sges(q.source().id(), locals@, *remote, read),
    ensures
        r matches Ok(w) ==> w@.access == sge_transfer_access(read, locals@, remote.slot_ref())
            && w@.effect == sge_copy_effect(read, locals@, remote.slot_ref()) && w@.after == (
        if fence {
            q.reads()
        } else {
            ISet::empty()
        }),
{
    if locals.len() > q.connection.config.max_send_sge as usize {
        return Err(RdmaError(22));
    }
    let mut storage = Scratch::<Sge, 32>::new();
    let sges = storage.buffer(locals.len())?;
    encode_sges(sges, locals, remote)?;
    let d = WrDesc::new(remote, id, sges.len() as u32, read, fence);
    status(unsafe { vc_transfer_sg(q.connection.raw.as_ptr(), &d, sges.as_ptr()) })?;
    Ok(
        Tracked(
            PostedTransfer {
                access: sge_transfer_access(read, locals@, remote.slot_ref()),
                effect: sge_copy_effect(read, locals@, remote.slot_ref()),
                after: if fence {
                    q.reads()
                } else {
                    ISet::empty()
                },
            },
        ),
    )
}

/// Evidence from the native doorbell. Only the accepted descriptors have a
/// copy effect. The caller supplies the QP read frontier at this WR's position.
#[cfg_attr(not(verus_only), allow(dead_code))]
pub(super) tracked struct EnqueuedPrefix<'a> {
    ghost descriptors: Seq<TransferRequest<'a>>,
    ghost cursor: int,
}

impl<'a> EnqueuedPrefix<'a> {
    pub(super) closed spec fn descriptors(&self) -> Seq<TransferRequest<'a>> {
        self.descriptors
    }

    pub(super) closed spec fn cursor(&self) -> int {
        self.cursor
    }

    pub(super) proof fn work(
        tracked &mut self,
        i: int,
        reads: ISet<TransferEvent>,
    ) -> (tracked work: PostedTransfer)
        requires
            0 <= i < old(self).descriptors().len(),
            i == old(self).cursor(),
        ensures
            final(self).descriptors() == old(self).descriptors(),
            final(self).cursor() == old(self).cursor() + 1,
            ({
                let r = old(self).descriptors()[i];
                &&& work.access == sge_transfer_access(r.read, r.locals@, r.remote.slot_ref())
                &&& work.effect == sge_copy_effect(r.read, r.locals@, r.remote.slot_ref())
                &&& work.after == (if r.fence {
                    reads
                } else {
                    ISet::empty()
                })
            }),
    {
        let r = self.descriptors[i];
        self.cursor = self.cursor + 1;
        PostedTransfer {
            access: sge_transfer_access(r.read, r.locals@, r.remote.slot_ref()),
            effect: sge_copy_effect(r.read, r.locals@, r.remote.slot_ref()),
            after: if r.fence {
                reads
            } else {
                ISet::empty()
            },
        }
    }
}

/// Coverage, behavior and precedence: exactly the returned prefix was enqueued,
/// in descriptor order, with each descriptor's scatter list and fence bit.
#[verifier::external_body]
pub(super) fn post_batch<'a>(q: &QueuePair, requests: &[TransferRequest<'a>]) -> (r: (
    usize,
    Option<RdmaError>,
    Tracked<EnqueuedPrefix<'a>>,
))
    requires
        forall|i: int|
            0 <= i < requests.len() ==> {
                let r = #[trigger] requests@[i];
                q.valid_sges(q.source().id(), r.locals@, r.remote, r.read)
            },
    ensures
        if r.1.is_none() {
            r.0 == requests.len()
        } else {
            r.0 <= requests.len()
        },
        r.2@.descriptors() == requests@.take(r.0 as int),
        r.2@.cursor() == 0,
{
    let post = || -> Result<(usize, Option<RdmaError>), RdmaError>
        {
            if requests.is_empty() {
                return Ok((0, None));
            }
            let total = requests.iter().try_fold(
                0usize,
                |n, r| n.checked_add(r.locals.len()).ok_or(RdmaError(22)),
            )?;
            let mut descriptors = Scratch::<WrDesc, 32>::new();
            let mut segments = Scratch::<Sge, 64>::new();
            let descs = descriptors.buffer(requests.len())?;
            let sges = segments.buffer(total)?;
            let mut offset = 0;
            for (r, d) in requests.iter().zip(descs.iter_mut()) {
                let n = r.locals.len();
                if n > q.connection.config.max_send_sge as usize {
                    return Err(RdmaError(22));
                }
                encode_sges(&mut sges[offset..offset + n], r.locals, &r.remote)?;
                *d = WrDesc::new(&r.remote, r.wr_id, n as u32, r.read, r.fence);
                offset += n;
            }
            let mut posted = 0;
            let rc = unsafe {
                vc_post_batch(
                    q.connection.raw.as_ptr(),
                    descs.as_ptr(),
                    descs.len(),
                    sges.as_ptr(),
                    total,
                    &mut posted,
                )
            };
            Ok((posted, status(rc).err()))
        };
    let (count, error) = post().unwrap_or_else(|e| (0, Some(e)));
    (count, error, Tracked(EnqueuedPrefix { descriptors: requests@.take(count as int), cursor: 0 }))
}

#[derive(Clone, Copy)]
#[repr(u32)]
#[cfg_attr(not(verus_only), allow(dead_code))]
pub(super) enum WorkKind {
    Data,
    BindWindow,
    LocalInvalidate,
}

pub(super) open spec fn matches_pending(kind: WorkKind, pending: PendingKind) -> bool {
    match pending {
        PendingKind::DataTransfer { .. } => kind == WorkKind::Data,
        PendingKind::BindWindow { .. } => kind == WorkKind::BindWindow,
        PendingKind::LocalInvalidate { .. } => kind == WorkKind::LocalInvalidate,
    }
}

pub(super) open spec fn observed_cqe(
    evidence: ObservedEvents,
    id: InstanceId,
    node: NodeId,
    pending: PendingKind,
    status: i32,
) -> bool {
    pending matches PendingKind::DataTransfer { event } ==> {
        &&& evidence.observed(id, node, ISet::empty().insert(event))
        &&& (status == 0 ==> evidence.succeeded(id, event))
    }
}

#[verifier::external_body]
fn cqe_evidence(cq: &CompletionQueue, id: u64, status: i32) -> (r: Tracked<ObservedEvents>)
    ensures
        observed_cqe(r@, cq.infos().instance_id(), cq.observer(), cq.pending()[id].kind, status),
{
    let ghost completed = match cq.pending()[id].kind {
        PendingKind::DataTransfer { event } => ISet::empty().insert(event),
        _ => ISet::empty(),
    };
    let ghost successful = if status == 0 {
        completed
    } else {
        ISet::empty()
    };
    unsafe {
        ObservedEvents::from_completion(
            Ghost(cq.infos().instance_id()),
            Ghost(cq.observer()),
            Ghost(completed),
            Ghost(successful),
        )
    }
}

/// One poll consumes distinct cookies from this CQ, including failed WRs.
#[verifier::external_body]
pub(super) fn poll_batch(cq: &CompletionQueue, max_entries: usize) -> (r: Result<
    Vec<(u64, i32, WorkKind, Tracked<ObservedEvents>)>,
    RdmaError,
>)
    ensures
        r matches Ok(v) ==> v.len() <= max_entries && (forall|i: int|
            #![trigger v@[i]]
            0 <= i < v.len() ==> cq.pending().contains_key(v@[i].0) && matches_pending(
                v@[i].2,
                cq.pending()[v@[i].0].kind,
            ) && observed_cqe(
                v@[i].3@,
                cq.infos().instance_id(),
                cq.observer(),
                cq.pending()[v@[i].0].kind,
                v@[i].1,
            )) && (forall|i: int, j: int|
            0 <= i < j < v.len() ==> (#[trigger] v@[i]).0 != (#[trigger] v@[j]).0),
{
    if max_entries == 0 {
        return Ok(Vec::new());
    }
    {
        let drained = cq.raw.drain_failures(max_entries)?;
        if !drained.is_empty() {
            let mut result = Vec::new();
            result.try_reserve_exact(drained.len()).map_err(|_| RdmaError(12))?;
            result.extend(
                drained.into_iter().map(
                    |(id, status)| (id, status, WorkKind::BindWindow, cqe_evidence(cq, id, status)),
                ),
            );
            return Ok(result);
        }
    }
    let max = i32::try_from(max_entries).map_err(|_| RdmaError(22))?;
    let n = unsafe { vc_poll_batch(cq.raw.as_ptr(), max) };
    if n == 0 {
        return Ok(Vec::new());
    }
    if n < 0 {
        return Err(RdmaError(n));
    }
    let mut result = Vec::new();
    result.try_reserve_exact(n as usize).map_err(|_| RdmaError(12))?;
    let mut raw = [RawCompletion::default();64];
    while result.len() < n as usize {
        let count = raw.len().min(n as usize - result.len());
        unsafe { vc_take_batch(cq.raw.as_ptr(), raw.as_mut_ptr(), count as i32) };
        for wc in &raw [..count] {
            result.push((wc.id, wc.status, wc.kind, cqe_evidence(cq, wc.id, wc.status)));
        }
    }
    Ok(result)
}

/// The HCA returns the cookie posted for this WR on this CQ, including on error.
#[verifier::external_body]
pub(super) fn poll(cq: &CompletionQueue) -> (r: Result<
    Option<(u64, i32, WorkKind, Tracked<ObservedEvents>)>,
    RdmaError,
>)
    ensures
        r matches Ok(Some((id, status, kind, evidence))) ==> cq.pending().contains_key(id)
            && matches_pending(kind, cq.pending()[id].kind) && observed_cqe(
            evidence@,
            cq.infos().instance_id(),
            cq.observer(),
            cq.pending()[id].kind,
            status,
        ),
{
    if let Some((id, status)) = cq.raw.pop_failure() {
        return Ok(Some((id, status, WorkKind::BindWindow, cqe_evidence(cq, id, status))));
    }
    let mut wc = RawCompletion::default();
    match unsafe { vc_poll(cq.raw.as_ptr(), &mut wc.id, &mut wc.status, &mut wc.kind) } {
        0 => Ok(None),
        1 => Ok(Some((wc.id, wc.status, wc.kind, cqe_evidence(cq, wc.id, wc.status)))),
        e => Err(RdmaError(e)),
    }
}

#[verifier::external_body]
pub(super) fn close(ctx: RawDeviceCtxGuard) -> Result<(), RdmaError> {
    ctx.close()
}

#[verifier::external_body]
pub(super) fn alloc_pd(ctx: &RawDeviceCtxGuard) -> Result<RawPdGuard, RdmaError> {
    // SAFETY: `ctx` is a live ibverbs device context.
    checked(unsafe { ibv_alloc_pd(ctx.as_ptr()) }).map(|raw| RawPdGuard::new(raw, ctx.clone()))
}

#[verifier::external_body]
pub(super) fn dealloc_pd(pd: RawPdGuard) -> Result<(), RdmaError> {
    pd.destroy()
}

#[verifier::external_body]
pub(super) fn destroy_qp(qp: &RawQpGuard) -> Result<(), RdmaError> {
    qp.destroy()
}

#[verifier::external_body]
pub(super) fn destroy_cq(cq: RawCqGuard) -> Result<(), RdmaError> {
    cq.destroy()
}

/// Release a window after local invalidation or reset of its owning QP.
#[verifier::external_body]
pub(super) fn dealloc_fenced_window(window: &MemoryWindow) -> (r: Result<
    Tracked<CompletedFence>,
    RdmaError,
>)
    requires
        window.state() is Binding || window.state() is Bound || window.state() is Invalidating,
        window.state().binding().share is Some,
    ensures
        r matches Ok(evidence) ==> evidence@.matches(
            window.state().binding().instance,
            window.state().binding().slot.loc,
            window.state().binding().share->Some_0,
        ),
{
    dealloc_window(&window.raw)?;
    let ghost binding = window.state().binding();
    Ok(
        unsafe {
            CompletedFence::from_fence(
                Ghost(binding.instance),
                Ghost(binding.slot.loc),
                Ghost(binding.share->Some_0),
            )
        },
    )
}

#[verifier::external_body]
pub(super) fn dealloc_window(mw: &RawMwGuard) -> Result<(), RdmaError> {
    let raw = mw.as_ptr();
    if !raw.is_null() {
        // SAFETY: `raw` is a live `ibv_mw` pointer owned by `mw`.
        status(unsafe { vc_dealloc_window(raw) })?;
        mw.disarm();
    }
    Ok(())
}

#[verifier::external_body]
pub(super) fn error(p: *mut u8) -> Result<(), RdmaError> {
    status(unsafe { vc_error(p) })
}

#[verifier::external_body]
pub(super) fn reset(p: *mut u8) -> Result<(), RdmaError> {
    status(unsafe { vc_reset(p) })
}

} // verus!
