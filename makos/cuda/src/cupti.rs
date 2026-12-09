//! Built-in on-demand CUPTI kernel timing via runtime `dlopen` (`libcupti.so`).
//!
//! Default-off with zero runtime overhead when disabled (`libcupti.so` is never even `dlopen`ed
//! until [`begin_session`] is called). Automatically negotiates Blackwell Hardware Event System
//! (`cuptiActivityEnableHWTrace`) on `sm_100+` / `sm_120` with seamless fallback to CUPTI
//! Activity software timestamps on Hopper (`sm_90a`) and older GPUs, attributing every executed
//! kernel back to its `(program_name, call_idx, op_name, lane)` across both eager execution and
//! multi-lane CUDA Graph replay.

#![allow(non_camel_case_types, non_snake_case)]

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::ffi::{CStr, c_char, c_int, c_uint, c_void};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use serde::{Deserialize, Serialize};

use crate::error::CudaError;
use crate::sys::{CUcontext, CUgraph, CUgraphExec, CudaContext, DynLib};

// ============================================================================
// CUDA 13.0.2 CUPTI C ABI Constants & Structs (verified by unit tests)
// ============================================================================

type CUptiResult = c_int;
type CUpti_ActivityKind = c_uint;
type CUpti_ExternalCorrelationKind = c_uint;
type CUpti_CallbackDomain = c_uint;
type CUpti_CallbackId = c_uint;
type CUpti_SubscriberHandle = *mut c_void;
type CUgraphNode = *mut c_void;

const CUPTI_SUCCESS: CUptiResult = 0;
const CUPTI_ERROR_MAX_LIMIT_REACHED: CUptiResult = 12;

const CUPTI_ACTIVITY_KIND_KERNEL: CUpti_ActivityKind = 3;
const CUPTI_ACTIVITY_KIND_DRIVER: CUpti_ActivityKind = 4;
const CUPTI_ACTIVITY_KIND_RUNTIME: CUpti_ActivityKind = 5;
const CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL: CUpti_ActivityKind = 10;
const CUPTI_ACTIVITY_KIND_EXTERNAL_CORRELATION: CUpti_ActivityKind = 39;

const CUPTI_EXTERNAL_CORRELATION_KIND_CUSTOM0: CUpti_ExternalCorrelationKind = 3;
const CUPTI_ACTIVITY_FLAG_FLUSH_FORCED: u32 = 1;

const CUPTI_CB_DOMAIN_RESOURCE: CUpti_CallbackDomain = 3;
const CUPTI_CBID_RESOURCE_GRAPHNODE_CREATED: CUpti_CallbackId = 13;
const CUPTI_CBID_RESOURCE_GRAPHNODE_CLONED: CUpti_CallbackId = 20;

/// Activity buffer size allocated per CUPTI request callback (256 KiB, 8-byte aligned).
const ACTIVITY_BUF_WORDS: usize = 32 * 1024;

#[repr(C)]
struct CUpti_Activity {
    kind: CUpti_ActivityKind,
    _pad: u32,
}

/// Exact C ABI layout of `CUpti_ActivityExternalCorrelation` (24 bytes, align 8).
#[repr(C)]
struct CUpti_ActivityExternalCorrelation {
    kind: CUpti_ActivityKind,
    externalKind: CUpti_ExternalCorrelationKind,
    externalId: u64,
    correlationId: u32,
    _pad: u32,
}

/// Exact C ABI layout of `CUpti_ActivityKernel10` (216 bytes, align 8) matching CUDA 12/13 headers.
#[repr(C)]
struct CUpti_ActivityKernel10 {
    kind: CUpti_ActivityKind,
    _cache_and_regs: [u8; 12],
    start: u64,
    end: u64,
    completed: u64,
    deviceId: u32,
    contextId: u32,
    streamId: u32,
    gridX: i32,
    gridY: i32,
    gridZ: i32,
    blockX: i32,
    blockY: i32,
    blockZ: i32,
    staticSharedMemory: i32,
    dynamicSharedMemory: i32,
    localMemoryPerThread: u32,
    localMemoryTotal: u32,
    correlationId: u32,
    gridId: i64,
    name: *const c_char,
    _mid_fields: [u8; 32],
    graphNodeId: u64,
    shmemLimitConfig: u32,
    graphId: u32,
    _tail_fields: [u8; 56],
}

/// Exact C ABI layout of `CUpti_ResourceData` (24 bytes, align 8).
#[repr(C)]
struct CUpti_ResourceData {
    context: CUcontext,
    resourceHandle: *mut c_void,
    resourceDescriptor: *mut c_void,
}

/// Exact C ABI layout of `CUpti_GraphData` (56 bytes, align 8).
#[repr(C)]
struct CUpti_GraphData {
    graph: CUgraph,
    originalGraph: CUgraph,
    node: CUgraphNode,
    originalNode: CUgraphNode,
    nodeType: c_uint,
    _pad: c_uint,
    dependency: CUgraphNode,
    graphExec: CUgraphExec,
}

type BufferRequestCb = extern "C" fn(*mut *mut u8, *mut usize, *mut usize);
type BufferCompleteCb = extern "C" fn(CUcontext, u32, *mut u8, usize, usize);
type ResourceCb = extern "C" fn(*mut c_void, CUpti_CallbackDomain, CUpti_CallbackId, *const c_void);

// ============================================================================
// Public Types
// ============================================================================

/// Active CUPTI timestamp acquisition backend negotiated for the GPU architecture.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CuptiTimestampSource {
    /// Blackwell Hardware Event System (`cuptiActivityEnableHWTrace(1)`).
    HardwareEventSystem,
    /// Portable CUPTI Activity software timestamps (`sm_80`–`sm_90a` and HES fallback).
    ActivitySoftware,
}

impl CuptiTimestampSource {
    /// Canonical lowercase label for CLI fact lines and reports.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::HardwareEventSystem => "hes_hw",
            Self::ActivitySoftware => "activity_sw",
        }
    }
}

/// One GPU kernel execution record attributed back to its originating `StepGraph` call.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct KernelTimingRecord {
    pub program_name: Option<String>,
    pub call_idx: Option<usize>,
    pub op_name: Option<String>,
    pub lane: Option<usize>,
    pub kernel_name: String,
    pub start_ns: u64,
    pub end_ns: u64,
    pub duration_ns: u64,
    pub device_id: u32,
    pub stream_id: u32,
    pub grid: [i32; 3],
    pub block: [i32; 3],
    pub graph_id: u32,
    pub graph_node_id: u64,
    pub correlation_id: u32,
}

/// Complete captured CUPTI kernel trace returned by [`crate::Engine::end_cupti_trace`].
#[must_use]
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CuptiTraceCapture {
    pub timestamp_source: CuptiTimestampSource,
    pub records: Vec<KernelTimingRecord>,
    pub dropped_records: usize,
}

impl CuptiTraceCapture {
    /// Wall-clock GPU execution span (`max(end_ns) - min(start_ns)`) across all captured kernels.
    #[must_use]
    pub fn total_gpu_span_ns(&self) -> u64 {
        let mut min_start = u64::MAX;
        let mut max_end = 0u64;
        for r in &self.records {
            if r.start_ns > 0 && r.end_ns >= r.start_ns {
                min_start = min_start.min(r.start_ns);
                max_end = max_end.max(r.end_ns);
            }
        }
        if min_start <= max_end && min_start != u64::MAX {
            max_end - min_start
        } else {
            0
        }
    }
}

/// Attribution tag linking a CUPTI kernel launch or CUDA Graph node back to a `StepGraph` call.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CallAttribution {
    pub(crate) program_name: String,
    pub(crate) call_idx: usize,
    pub(crate) op_name: String,
    pub(crate) lane: usize,
}

// ============================================================================
// Lazily Loaded `libcupti.so` Table
// ============================================================================

struct CuptiLib {
    _lib: DynLib,
    cuptiGetResultString: unsafe extern "C" fn(CUptiResult, *mut *const c_char) -> CUptiResult,
    cuptiActivityRegisterCallbacks:
        unsafe extern "C" fn(BufferRequestCb, BufferCompleteCb) -> CUptiResult,
    cuptiActivityEnable: unsafe extern "C" fn(CUpti_ActivityKind) -> CUptiResult,
    cuptiActivityDisable: unsafe extern "C" fn(CUpti_ActivityKind) -> CUptiResult,
    cuptiActivityFlushAll: unsafe extern "C" fn(u32) -> CUptiResult,
    cuptiActivityGetNextRecord:
        unsafe extern "C" fn(*mut u8, usize, *mut *mut CUpti_Activity) -> CUptiResult,
    cuptiActivityGetNumDroppedRecords:
        unsafe extern "C" fn(CUcontext, u32, *mut usize) -> CUptiResult,
    cuptiActivityPushExternalCorrelationId:
        unsafe extern "C" fn(CUpti_ExternalCorrelationKind, u64) -> CUptiResult,
    cuptiActivityPopExternalCorrelationId:
        unsafe extern "C" fn(CUpti_ExternalCorrelationKind, *mut u64) -> CUptiResult,
    cuptiSubscribe:
        unsafe extern "C" fn(*mut CUpti_SubscriberHandle, ResourceCb, *mut c_void) -> CUptiResult,
    cuptiEnableCallback: unsafe extern "C" fn(
        u32,
        CUpti_SubscriberHandle,
        CUpti_CallbackDomain,
        CUpti_CallbackId,
    ) -> CUptiResult,
    cuptiGetGraphNodeId: unsafe extern "C" fn(CUgraphNode, *mut u64) -> CUptiResult,
    cuptiActivityEnableHWTrace: Option<unsafe extern "C" fn(u8) -> CUptiResult>,
}

static CUPTI_LIB: OnceLock<Result<CuptiLib, CudaError>> = OnceLock::new();

impl CuptiLib {
    fn load() -> Result<&'static Self, CudaError> {
        CUPTI_LIB
            .get_or_init(Self::init_once)
            .as_ref()
            .map_err(Clone::clone)
    }

    fn init_once() -> Result<Self, CudaError> {
        let lib = DynLib::open_any(
            &[
                "libcupti.so.13",
                "libcupti.so",
                "libcupti.so.12",
                "/usr/local/cuda/lib64/libcupti.so.13",
                "/usr/local/cuda/lib64/libcupti.so",
                "/usr/local/cuda/extras/CUPTI/lib64/libcupti.so",
            ],
            "dlopen(libcupti)",
        )?;
        Ok(Self {
            cuptiGetResultString: lib.symbol("cuptiGetResultString")?,
            cuptiActivityRegisterCallbacks: lib.symbol("cuptiActivityRegisterCallbacks")?,
            cuptiActivityEnable: lib.symbol("cuptiActivityEnable")?,
            cuptiActivityDisable: lib.symbol("cuptiActivityDisable")?,
            cuptiActivityFlushAll: lib.symbol("cuptiActivityFlushAll")?,
            cuptiActivityGetNextRecord: lib.symbol("cuptiActivityGetNextRecord")?,
            cuptiActivityGetNumDroppedRecords: lib.symbol("cuptiActivityGetNumDroppedRecords")?,
            cuptiActivityPushExternalCorrelationId: lib
                .symbol("cuptiActivityPushExternalCorrelationId")?,
            cuptiActivityPopExternalCorrelationId: lib
                .symbol("cuptiActivityPopExternalCorrelationId")?,
            cuptiSubscribe: lib.symbol("cuptiSubscribe")?,
            cuptiEnableCallback: lib.symbol("cuptiEnableCallback")?,
            cuptiGetGraphNodeId: lib.symbol("cuptiGetGraphNodeId")?,
            cuptiActivityEnableHWTrace: lib.optional_symbol("cuptiActivityEnableHWTrace"),
            _lib: lib,
        })
    }

    fn check(&self, rc: CUptiResult, subject: &str) -> Result<(), CudaError> {
        if rc == CUPTI_SUCCESS {
            return Ok(());
        }
        let mut msg_ptr: *const c_char = std::ptr::null();
        // SAFETY: `msg_ptr` is a valid stack out-pointer for `cuptiGetResultString`.
        let _ = unsafe { (self.cuptiGetResultString)(rc, &mut msg_ptr) };
        let desc = if msg_ptr.is_null() {
            format!("CUptiResult({rc})")
        } else {
            // SAFETY: Non-null pointer returned by `cuptiGetResultString` is a static NUL-terminated string.
            unsafe { CStr::from_ptr(msg_ptr) }
                .to_string_lossy()
                .into_owned()
        };
        Err(CudaError::cuda_driver(
            subject,
            "CUPTI_SUCCESS (0)",
            format!("{desc} ({rc})"),
            "CUPTI profiling operation failed",
        ))
    }
}

// ============================================================================
// Process-Global CUPTI Collector State & Thread-Local Call Attribution
// ============================================================================

struct RawKernelRecord {
    kernel_name: String,
    start_ns: u64,
    end_ns: u64,
    device_id: u32,
    stream_id: u32,
    grid: [i32; 3],
    block: [i32; 3],
    graph_id: u32,
    graph_node_id: u64,
    correlation_id: u32,
}

struct CuptiState {
    callbacks_registered: bool,
    subscriber: usize,
    active_source: CuptiTimestampSource,
    /// Persistent graph-node ID -> CallAttribution table retained across sessions so already
    /// captured graphs continue attributing accurately on every replay.
    graph_node_map: BTreeMap<u64, CallAttribution>,
    /// Per-session eager external correlation tag -> CallAttribution.
    ext_tag_map: BTreeMap<u64, CallAttribution>,
    /// Per-session CUPTI correlationId -> external correlation tag.
    corr_to_ext: BTreeMap<u32, u64>,
    raw_kernels: Vec<RawKernelRecord>,
    dropped_records: usize,
}

impl Default for CuptiState {
    fn default() -> Self {
        Self {
            callbacks_registered: false,
            subscriber: 0,
            active_source: CuptiTimestampSource::ActivitySoftware,
            graph_node_map: BTreeMap::new(),
            ext_tag_map: BTreeMap::new(),
            corr_to_ext: BTreeMap::new(),
            raw_kernels: Vec::new(),
            dropped_records: 0,
        }
    }
}

static TRACING_ACTIVE: AtomicBool = AtomicBool::new(false);
static NEXT_EXT_TAG: AtomicU64 = AtomicU64::new(1);
static CUPTI_STATE: OnceLock<Mutex<CuptiState>> = OnceLock::new();

thread_local! {
    static ACTIVE_CALL_ATTR: RefCell<Option<CallAttribution>> = const { RefCell::new(None) };
    static IN_GRAPH_CAPTURE: RefCell<bool> = const { RefCell::new(false) };
}

fn state_mutex() -> &'static Mutex<CuptiState> {
    CUPTI_STATE.get_or_init(|| Mutex::new(CuptiState::default()))
}

/// Fast-path relaxed atomic check (`false` by default = zero CUPTI overhead).
#[inline]
pub(crate) fn is_tracing_active() -> bool {
    TRACING_ACTIVE.load(Ordering::Relaxed)
}

/// Marks the current thread as inside `cuStreamBeginCapture` .. `cuStreamEndCapture`.
pub(crate) struct GraphCaptureFlagGuard {
    prev: bool,
}

impl GraphCaptureFlagGuard {
    pub(crate) fn enter() -> Self {
        let prev = IN_GRAPH_CAPTURE.with(|cell| {
            let old = *cell.borrow();
            *cell.borrow_mut() = true;
            old
        });
        Self { prev }
    }
}

impl Drop for GraphCaptureFlagGuard {
    fn drop(&mut self) {
        IN_GRAPH_CAPTURE.with(|cell| {
            *cell.borrow_mut() = self.prev;
        });
    }
}

/// RAII call attribution guard active only while CUPTI tracing is enabled.
///
/// - During CUDA Graph capture: installs thread-local [`CallAttribution`] consumed by
///   `CUPTI_CBID_RESOURCE_GRAPHNODE_CREATED`.
/// - During eager execution: pushes an external correlation ID via
///   `cuptiActivityPushExternalCorrelationId` and pops it on drop.
pub(crate) struct CallScopeGuard {
    prev_attr: Option<CallAttribution>,
    pushed_ext: bool,
}

impl CallScopeGuard {
    pub(crate) fn enter(attr: CallAttribution) -> Self {
        let prev_attr = ACTIVE_CALL_ATTR.with(|cell| cell.borrow_mut().replace(attr.clone()));
        let capturing = IN_GRAPH_CAPTURE.with(|cell| *cell.borrow());
        let mut pushed_ext = false;
        if !capturing && let Ok(lib) = CuptiLib::load() {
            let tag = NEXT_EXT_TAG.fetch_add(1, Ordering::Relaxed);
            {
                let mut st = state_mutex()
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                st.ext_tag_map.insert(tag, attr);
            }
            // SAFETY: `tag` is an arbitrary 64-bit correlation ID pushed on the active thread;
            // matching pop is guaranteed by `CallScopeGuard::drop`.
            let rc = unsafe {
                (lib.cuptiActivityPushExternalCorrelationId)(
                    CUPTI_EXTERNAL_CORRELATION_KIND_CUSTOM0,
                    tag,
                )
            };
            if rc == CUPTI_SUCCESS {
                pushed_ext = true;
            }
        }
        Self {
            prev_attr,
            pushed_ext,
        }
    }
}

impl Drop for CallScopeGuard {
    fn drop(&mut self) {
        if self.pushed_ext
            && let Ok(lib) = CuptiLib::load()
        {
            let mut popped: u64 = 0;
            // SAFETY: Matches the exact `cuptiActivityPushExternalCorrelationId` call on this thread.
            let _ = unsafe {
                (lib.cuptiActivityPopExternalCorrelationId)(
                    CUPTI_EXTERNAL_CORRELATION_KIND_CUSTOM0,
                    &mut popped,
                )
            };
        }
        ACTIVE_CALL_ATTR.with(|cell| {
            *cell.borrow_mut() = self.prev_attr.take();
        });
    }
}

// ============================================================================
// CUPTI C Callbacks
// ============================================================================

extern "C" fn cupti_buffer_requested(
    buffer: *mut *mut u8,
    size: *mut usize,
    max_num_records: *mut usize,
) {
    let boxed: Box<[u64]> = vec![0u64; ACTIVITY_BUF_WORDS].into_boxed_slice();
    let byte_len = ACTIVITY_BUF_WORDS * std::mem::size_of::<u64>();
    let raw_ptr = Box::into_raw(boxed) as *mut u8;
    if !buffer.is_null() {
        // SAFETY: `buffer` is a valid non-null out-pointer provided by CUPTI.
        unsafe {
            *buffer = raw_ptr;
        }
    }
    if !size.is_null() {
        // SAFETY: `size` is a valid non-null out-pointer provided by CUPTI.
        unsafe {
            *size = byte_len;
        }
    }
    if !max_num_records.is_null() {
        // SAFETY: `max_num_records` is a valid non-null out-pointer provided by CUPTI.
        unsafe {
            *max_num_records = 0;
        }
    }
}

extern "C" fn cupti_buffer_completed(
    ctx: CUcontext,
    stream_id: u32,
    buffer: *mut u8,
    size: usize,
    valid_size: usize,
) {
    let Ok(lib) = CuptiLib::load() else {
        free_activity_buffer(buffer, size);
        return;
    };

    let mut dropped: usize = 0;
    // SAFETY: `dropped` is a valid stack out-pointer; `ctx` and `stream_id` come directly from CUPTI.
    let _ = unsafe { (lib.cuptiActivityGetNumDroppedRecords)(ctx, stream_id, &mut dropped) };

    let mut local_corrs: Vec<(u32, u64)> = Vec::new();
    let mut local_kernels: Vec<RawKernelRecord> = Vec::new();

    if !buffer.is_null() && valid_size > 0 {
        let mut record: *mut CUpti_Activity = std::ptr::null_mut();
        loop {
            // SAFETY: `buffer` holds `valid_size` initialized bytes filled by CUPTI and `record`
            // is a valid stack pointer updated in place by `cuptiActivityGetNextRecord`.
            let rc = unsafe { (lib.cuptiActivityGetNextRecord)(buffer, valid_size, &mut record) };
            if rc == CUPTI_ERROR_MAX_LIMIT_REACHED || rc != CUPTI_SUCCESS || record.is_null() {
                break;
            }
            // SAFETY: Non-null `record` points to a valid CUPTI activity header aligned inside `buffer`.
            let kind = unsafe { (*record).kind };
            if kind == CUPTI_ACTIVITY_KIND_EXTERNAL_CORRELATION {
                let ext_ptr = record as *const CUpti_ActivityExternalCorrelation;
                // SAFETY: `kind == CUPTI_ACTIVITY_KIND_EXTERNAL_CORRELATION` guarantees the record
                // layout matches `CUpti_ActivityExternalCorrelation`.
                let ext_kind = unsafe { (*ext_ptr).externalKind };
                if ext_kind == CUPTI_EXTERNAL_CORRELATION_KIND_CUSTOM0 {
                    // SAFETY: Same validated `CUpti_ActivityExternalCorrelation` pointer.
                    let corr_id = unsafe { (*ext_ptr).correlationId };
                    // SAFETY: Same validated `CUpti_ActivityExternalCorrelation` pointer.
                    let ext_id = unsafe { (*ext_ptr).externalId };
                    local_corrs.push((corr_id, ext_id));
                }
            } else if kind == CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL
                || kind == CUPTI_ACTIVITY_KIND_KERNEL
            {
                let k_ptr = record as *const CUpti_ActivityKernel10;
                // SAFETY: `kind` guarantees `k_ptr` points to a valid `CUpti_ActivityKernel10`.
                let k_ref = unsafe { &*k_ptr };
                let kernel_name = if k_ref.name.is_null() {
                    String::new()
                } else {
                    // SAFETY: Non-null `k_ref.name` is a CUPTI-managed NUL-terminated C string.
                    unsafe { CStr::from_ptr(k_ref.name) }
                        .to_string_lossy()
                        .into_owned()
                };
                local_kernels.push(RawKernelRecord {
                    kernel_name,
                    start_ns: k_ref.start,
                    end_ns: k_ref.end,
                    device_id: k_ref.deviceId,
                    stream_id: k_ref.streamId,
                    grid: [k_ref.gridX, k_ref.gridY, k_ref.gridZ],
                    block: [k_ref.blockX, k_ref.blockY, k_ref.blockZ],
                    graph_id: k_ref.graphId,
                    graph_node_id: k_ref.graphNodeId,
                    correlation_id: k_ref.correlationId,
                });
            }
        }
    }

    free_activity_buffer(buffer, size);

    if dropped > 0 || !local_corrs.is_empty() || !local_kernels.is_empty() {
        let mut st = state_mutex()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        st.dropped_records = st.dropped_records.saturating_add(dropped);
        for (c, e) in local_corrs {
            st.corr_to_ext.insert(c, e);
        }
        st.raw_kernels.extend(local_kernels);
    }
}

fn free_activity_buffer(buffer: *mut u8, size: usize) {
    if buffer.is_null() || !size.is_multiple_of(std::mem::size_of::<u64>()) {
        return;
    }
    let words = size / std::mem::size_of::<u64>();
    let slice_ptr = std::ptr::slice_from_raw_parts_mut(buffer as *mut u64, words);
    // SAFETY: `buffer` was allocated by `cupti_buffer_requested` via `Box<[u64]>` with `words` elements.
    let _reclaimed = unsafe { Box::from_raw(slice_ptr) };
}

extern "C" fn cupti_resource_callback(
    _userdata: *mut c_void,
    domain: CUpti_CallbackDomain,
    cbid: CUpti_CallbackId,
    cbdata: *const c_void,
) {
    if domain != CUPTI_CB_DOMAIN_RESOURCE || cbdata.is_null() {
        return;
    }
    let Ok(lib) = CuptiLib::load() else {
        return;
    };
    // SAFETY: `domain == CUPTI_CB_DOMAIN_RESOURCE` guarantees `cbdata` points to `CUpti_ResourceData`,
    // whose `resourceDescriptor` holds `*const CUpti_GraphData` for graph-node callbacks.
    let graph_data_ptr = unsafe { (*(cbdata as *const CUpti_ResourceData)).resourceDescriptor }
        as *const CUpti_GraphData;
    if graph_data_ptr.is_null() {
        return;
    }

    if cbid == CUPTI_CBID_RESOURCE_GRAPHNODE_CREATED {
        // SAFETY: Non-null `graph_data_ptr` points to a valid `CUpti_GraphData` for this callback.
        let node = unsafe { (*graph_data_ptr).node };
        if node.is_null() {
            return;
        }
        let attr_opt = ACTIVE_CALL_ATTR.with(|cell| cell.borrow().clone());
        if let Some(attr) = attr_opt {
            let mut node_id: u64 = 0;
            // SAFETY: `node` is a valid live `CUgraphNode` and `node_id` is a valid out-pointer.
            let rc = unsafe { (lib.cuptiGetGraphNodeId)(node, &mut node_id) };
            if rc == CUPTI_SUCCESS && node_id != 0 {
                let mut st = state_mutex()
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                st.graph_node_map.insert(node_id, attr);
            }
        }
    } else if cbid == CUPTI_CBID_RESOURCE_GRAPHNODE_CLONED {
        // SAFETY: Non-null `graph_data_ptr` points to a valid `CUpti_GraphData` for this callback.
        let orig_node = unsafe { (*graph_data_ptr).originalNode };
        // SAFETY: Same validated `CUpti_GraphData` pointer.
        let cloned_node = unsafe { (*graph_data_ptr).node };
        if orig_node.is_null() || cloned_node.is_null() {
            return;
        }
        let mut orig_id: u64 = 0;
        let mut cloned_id: u64 = 0;
        // SAFETY: `orig_node` is a valid `CUgraphNode` and `orig_id` is a valid out-pointer.
        let rc1 = unsafe { (lib.cuptiGetGraphNodeId)(orig_node, &mut orig_id) };
        // SAFETY: `cloned_node` is a valid `CUgraphNode` and `cloned_id` is a valid out-pointer.
        let rc2 = unsafe { (lib.cuptiGetGraphNodeId)(cloned_node, &mut cloned_id) };
        if rc1 == CUPTI_SUCCESS && rc2 == CUPTI_SUCCESS && orig_id != 0 && cloned_id != 0 {
            let mut st = state_mutex()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(attr) = st.graph_node_map.get(&orig_id).cloned() {
                st.graph_node_map.insert(cloned_id, attr);
            }
        }
    }
}

// ============================================================================
// Session Control (Begin / End)
// ============================================================================

/// Enables CUPTI kernel timing on `ctx`, negotiating Blackwell HES hardware timestamps when
/// available and falling back seamlessly to CUPTI Activity software timestamps on Hopper and older GPUs.
pub(crate) fn begin_session(ctx: &CudaContext) -> Result<CuptiTimestampSource, CudaError> {
    if TRACING_ACTIVE.load(Ordering::Acquire) {
        return Err(CudaError::caller_api(
            "Engine::begin_cupti_trace",
            "inactive CUPTI trace session",
            "already active",
            "nested or concurrent CUPTI trace sessions are not supported",
        ));
    }
    ctx.bind_current()?;
    let lib = CuptiLib::load()?;

    let (sm_major, _) = ctx.compute_capability();

    let (subscriber_raw, already_registered) = {
        let st = state_mutex()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        (st.subscriber, st.callbacks_registered)
    };

    if !already_registered {
        // SAFETY: `cupti_buffer_requested` and `cupti_buffer_completed` are static `extern "C"`
        // callbacks matching CUPTI's buffer callback signatures.
        let rc = unsafe {
            (lib.cuptiActivityRegisterCallbacks)(cupti_buffer_requested, cupti_buffer_completed)
        };
        lib.check(rc, "cuptiActivityRegisterCallbacks")?;
        let mut st = state_mutex()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        st.callbacks_registered = true;
    }

    let subscriber: CUpti_SubscriberHandle = if subscriber_raw == 0 {
        let mut sub: CUpti_SubscriberHandle = std::ptr::null_mut();
        // SAFETY: `sub` is a valid out-pointer and `cupti_resource_callback` is a static callback.
        let rc = unsafe {
            (lib.cuptiSubscribe)(&mut sub, cupti_resource_callback, std::ptr::null_mut())
        };
        lib.check(rc, "cuptiSubscribe")?;
        let mut st = state_mutex()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        st.subscriber = sub as usize;
        sub
    } else {
        subscriber_raw as CUpti_SubscriberHandle
    };

    // Negotiate Blackwell HES hardware timestamps on sm_100+ / sm_120, falling back smoothly on
    // Hopper (sm_90a) and older architectures or virtualized/MIG environments.
    let mut source = CuptiTimestampSource::ActivitySoftware;
    if sm_major >= 10
        && let Some(enable_hw) = lib.cuptiActivityEnableHWTrace
    {
        // SAFETY: CUDA driver is initialized via `ctx`; `1` requests HES hardware timestamps.
        let rc = unsafe { enable_hw(1) };
        if rc == CUPTI_SUCCESS {
            source = CuptiTimestampSource::HardwareEventSystem;
        }
    }

    let rollback =
        |node_on: bool, clone_on: bool, ext_on: bool, drv_on: bool, rt_on: bool, hw_on: bool| {
            if rt_on {
                // SAFETY: Roll back Runtime API activity on partial failure.
                let _ = unsafe { (lib.cuptiActivityDisable)(CUPTI_ACTIVITY_KIND_RUNTIME) };
            }
            if drv_on {
                // SAFETY: Roll back Driver API activity on partial failure.
                let _ = unsafe { (lib.cuptiActivityDisable)(CUPTI_ACTIVITY_KIND_DRIVER) };
            }
            if ext_on {
                // SAFETY: Roll back external correlation activity on partial failure.
                let _ =
                    unsafe { (lib.cuptiActivityDisable)(CUPTI_ACTIVITY_KIND_EXTERNAL_CORRELATION) };
            }
            if clone_on {
                // SAFETY: `subscriber` is valid; roll back graph-node clone callback on partial failure.
                let _ = unsafe {
                    (lib.cuptiEnableCallback)(
                        0,
                        subscriber,
                        CUPTI_CB_DOMAIN_RESOURCE,
                        CUPTI_CBID_RESOURCE_GRAPHNODE_CLONED,
                    )
                };
            }
            if node_on {
                // SAFETY: `subscriber` is valid; roll back graph-node creation callback on partial failure.
                let _ = unsafe {
                    (lib.cuptiEnableCallback)(
                        0,
                        subscriber,
                        CUPTI_CB_DOMAIN_RESOURCE,
                        CUPTI_CBID_RESOURCE_GRAPHNODE_CREATED,
                    )
                };
            }
            if hw_on && let Some(enable_hw) = lib.cuptiActivityEnableHWTrace {
                // SAFETY: Roll back HES hardware trace activation on partial failure.
                let _ = unsafe { enable_hw(0) };
            }
        };
    let hw_on = source == CuptiTimestampSource::HardwareEventSystem;

    // SAFETY: `subscriber` is a live `CUpti_SubscriberHandle` enabling graph-node creation callbacks.
    let rc_node = unsafe {
        (lib.cuptiEnableCallback)(
            1,
            subscriber,
            CUPTI_CB_DOMAIN_RESOURCE,
            CUPTI_CBID_RESOURCE_GRAPHNODE_CREATED,
        )
    };
    if let Err(err) = lib.check(rc_node, "cuptiEnableCallback(GRAPHNODE_CREATED)") {
        rollback(false, false, false, false, false, hw_on);
        return Err(err);
    }

    // SAFETY: `subscriber` is a live `CUpti_SubscriberHandle` enabling graph-node clone callbacks.
    let rc_clone = unsafe {
        (lib.cuptiEnableCallback)(
            1,
            subscriber,
            CUPTI_CB_DOMAIN_RESOURCE,
            CUPTI_CBID_RESOURCE_GRAPHNODE_CLONED,
        )
    };
    if let Err(err) = lib.check(rc_clone, "cuptiEnableCallback(GRAPHNODE_CLONED)") {
        rollback(true, false, false, false, false, hw_on);
        return Err(err);
    }

    // SAFETY: Activity callbacks are registered; enabling external correlation records for eager calls.
    let rc_ext = unsafe { (lib.cuptiActivityEnable)(CUPTI_ACTIVITY_KIND_EXTERNAL_CORRELATION) };
    if let Err(err) = lib.check(rc_ext, "cuptiActivityEnable(EXTERNAL_CORRELATION)") {
        rollback(true, true, false, false, false, hw_on);
        return Err(err);
    }

    // SAFETY: Enabling Driver API activity so CUPTI emits ExternalCorrelation links for `cuLaunchKernel`.
    let rc_drv = unsafe { (lib.cuptiActivityEnable)(CUPTI_ACTIVITY_KIND_DRIVER) };
    if let Err(err) = lib.check(rc_drv, "cuptiActivityEnable(DRIVER)") {
        rollback(true, true, true, false, false, hw_on);
        return Err(err);
    }

    // SAFETY: Enabling Runtime API activity so CUPTI emits ExternalCorrelation links for cuBLASLt launches.
    let rc_rt = unsafe { (lib.cuptiActivityEnable)(CUPTI_ACTIVITY_KIND_RUNTIME) };
    if let Err(err) = lib.check(rc_rt, "cuptiActivityEnable(RUNTIME)") {
        rollback(true, true, true, true, false, hw_on);
        return Err(err);
    }

    // SAFETY: Enabling non-serializing concurrent kernel activity records.
    let rc_kern = unsafe { (lib.cuptiActivityEnable)(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) };
    if let Err(err) = lib.check(rc_kern, "cuptiActivityEnable(CONCURRENT_KERNEL)") {
        rollback(true, true, true, true, true, hw_on);
        return Err(err);
    }

    {
        let mut st = state_mutex()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        st.active_source = source;
        st.ext_tag_map.clear();
        st.corr_to_ext.clear();
        st.raw_kernels.clear();
        st.dropped_records = 0;
    }

    TRACING_ACTIVE.store(true, Ordering::Release);
    Ok(source)
}

/// Flushes all pending CUPTI activity buffers, disables CUPTI collection and callbacks, and
/// returns attributed [`CuptiTraceCapture`] records sorted by `(start_ns, end_ns, correlation_id)`.
pub(crate) fn end_session(ctx: &CudaContext) -> Result<CuptiTraceCapture, CudaError> {
    if !TRACING_ACTIVE.swap(false, Ordering::AcqRel) {
        return Err(CudaError::caller_api(
            "Engine::end_cupti_trace",
            "active CUPTI trace session",
            "inactive",
            "end_cupti_trace called without an active begin_cupti_trace session",
        ));
    }
    ctx.bind_current()?;
    let lib = CuptiLib::load()?;

    // SAFETY: Force-flushes all buffered CUPTI records synchronously through `cupti_buffer_completed`.
    let flush_rc = unsafe { (lib.cuptiActivityFlushAll)(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED) };

    // SAFETY: Disables concurrent kernel activity collection so tracing returns to zero overhead.
    let _ = unsafe { (lib.cuptiActivityDisable)(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) };
    // SAFETY: Disables Runtime API activity collection.
    let _ = unsafe { (lib.cuptiActivityDisable)(CUPTI_ACTIVITY_KIND_RUNTIME) };
    // SAFETY: Disables Driver API activity collection.
    let _ = unsafe { (lib.cuptiActivityDisable)(CUPTI_ACTIVITY_KIND_DRIVER) };
    // SAFETY: Disables external correlation activity collection.
    let _ = unsafe { (lib.cuptiActivityDisable)(CUPTI_ACTIVITY_KIND_EXTERNAL_CORRELATION) };

    let (subscriber_raw, was_hw_trace) = {
        let st = state_mutex()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        (
            st.subscriber,
            st.active_source == CuptiTimestampSource::HardwareEventSystem,
        )
    };
    if was_hw_trace && let Some(enable_hw) = lib.cuptiActivityEnableHWTrace {
        // SAFETY: Disables Blackwell HES hardware trace so tracing returns to zero overhead.
        let _ = unsafe { enable_hw(0) };
    }
    if subscriber_raw != 0 {
        let sub = subscriber_raw as CUpti_SubscriberHandle;
        // SAFETY: `sub` is a valid subscribed handle; disabling graph-node creation callbacks.
        let _ = unsafe {
            (lib.cuptiEnableCallback)(
                0,
                sub,
                CUPTI_CB_DOMAIN_RESOURCE,
                CUPTI_CBID_RESOURCE_GRAPHNODE_CREATED,
            )
        };
        // SAFETY: `sub` is a valid subscribed handle; disabling graph-node clone callbacks.
        let _ = unsafe {
            (lib.cuptiEnableCallback)(
                0,
                sub,
                CUPTI_CB_DOMAIN_RESOURCE,
                CUPTI_CBID_RESOURCE_GRAPHNODE_CLONED,
            )
        };
    }

    lib.check(flush_rc, "cuptiActivityFlushAll")?;

    let mut st = state_mutex()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let source = st.active_source;
    let dropped_records = st.dropped_records;
    let raw_kernels = std::mem::take(&mut st.raw_kernels);
    let corr_to_ext = std::mem::take(&mut st.corr_to_ext);
    let ext_tag_map = std::mem::take(&mut st.ext_tag_map);

    let mut records = Vec::with_capacity(raw_kernels.len());
    for raw in raw_kernels {
        let attr = if raw.graph_node_id != 0 {
            st.graph_node_map.get(&raw.graph_node_id)
        } else {
            None
        }
        .or_else(|| {
            corr_to_ext
                .get(&raw.correlation_id)
                .and_then(|ext_id| ext_tag_map.get(ext_id))
        });

        let duration_ns = raw.end_ns.saturating_sub(raw.start_ns);
        records.push(KernelTimingRecord {
            program_name: attr.map(|a| a.program_name.clone()),
            call_idx: attr.map(|a| a.call_idx),
            op_name: attr.map(|a| a.op_name.clone()),
            lane: attr.map(|a| a.lane),
            kernel_name: raw.kernel_name,
            start_ns: raw.start_ns,
            end_ns: raw.end_ns,
            duration_ns,
            device_id: raw.device_id,
            stream_id: raw.stream_id,
            grid: raw.grid,
            block: raw.block,
            graph_id: raw.graph_id,
            graph_node_id: raw.graph_node_id,
            correlation_id: raw.correlation_id,
        });
    }

    records.sort_by_key(|r| (r.start_ns, r.end_ns, r.correlation_id));

    Ok(CuptiTraceCapture {
        timestamp_source: source,
        records,
        dropped_records,
    })
}

#[cfg(test)]
mod tests {
    use std::mem::{offset_of, size_of};

    use super::*;

    #[test]
    fn cupti_c_abi_layouts_match_cuda_13_headers() {
        assert_eq!(size_of::<CUpti_Activity>(), 8);
        assert_eq!(size_of::<CUpti_ActivityExternalCorrelation>(), 24);
        assert_eq!(offset_of!(CUpti_ActivityExternalCorrelation, kind), 0);
        assert_eq!(
            offset_of!(CUpti_ActivityExternalCorrelation, externalKind),
            4
        );
        assert_eq!(offset_of!(CUpti_ActivityExternalCorrelation, externalId), 8);
        assert_eq!(
            offset_of!(CUpti_ActivityExternalCorrelation, correlationId),
            16
        );

        assert_eq!(size_of::<CUpti_ActivityKernel10>(), 216);
        assert_eq!(offset_of!(CUpti_ActivityKernel10, kind), 0);
        assert_eq!(offset_of!(CUpti_ActivityKernel10, start), 16);
        assert_eq!(offset_of!(CUpti_ActivityKernel10, end), 24);
        assert_eq!(offset_of!(CUpti_ActivityKernel10, completed), 32);
        assert_eq!(offset_of!(CUpti_ActivityKernel10, deviceId), 40);
        assert_eq!(offset_of!(CUpti_ActivityKernel10, contextId), 44);
        assert_eq!(offset_of!(CUpti_ActivityKernel10, streamId), 48);
        assert_eq!(offset_of!(CUpti_ActivityKernel10, gridX), 52);
        assert_eq!(offset_of!(CUpti_ActivityKernel10, blockX), 64);
        assert_eq!(offset_of!(CUpti_ActivityKernel10, correlationId), 92);
        assert_eq!(offset_of!(CUpti_ActivityKernel10, name), 104);
        assert_eq!(offset_of!(CUpti_ActivityKernel10, graphNodeId), 144);
        assert_eq!(offset_of!(CUpti_ActivityKernel10, graphId), 156);

        assert_eq!(size_of::<CUpti_ResourceData>(), 24);
        assert_eq!(offset_of!(CUpti_ResourceData, context), 0);
        assert_eq!(offset_of!(CUpti_ResourceData, resourceHandle), 8);
        assert_eq!(offset_of!(CUpti_ResourceData, resourceDescriptor), 16);

        assert_eq!(size_of::<CUpti_GraphData>(), 56);
        assert_eq!(offset_of!(CUpti_GraphData, graph), 0);
        assert_eq!(offset_of!(CUpti_GraphData, originalGraph), 8);
        assert_eq!(offset_of!(CUpti_GraphData, node), 16);
        assert_eq!(offset_of!(CUpti_GraphData, originalNode), 24);
        assert_eq!(offset_of!(CUpti_GraphData, nodeType), 32);
        assert_eq!(offset_of!(CUpti_GraphData, dependency), 40);
        assert_eq!(offset_of!(CUpti_GraphData, graphExec), 48);
    }

    #[test]
    fn cupti_default_is_off_and_span_calc_works() {
        assert!(!is_tracing_active());
        let cap = CuptiTraceCapture {
            timestamp_source: CuptiTimestampSource::ActivitySoftware,
            records: vec![
                KernelTimingRecord {
                    program_name: Some("main".to_owned()),
                    call_idx: Some(0),
                    op_name: Some("op_a".to_owned()),
                    lane: Some(0),
                    kernel_name: "k0".to_owned(),
                    start_ns: 1000,
                    end_ns: 1500,
                    duration_ns: 500,
                    device_id: 0,
                    stream_id: 7,
                    grid: [1, 1, 1],
                    block: [32, 1, 1],
                    graph_id: 0,
                    graph_node_id: 0,
                    correlation_id: 1,
                },
                KernelTimingRecord {
                    program_name: Some("main".to_owned()),
                    call_idx: Some(1),
                    op_name: Some("op_b".to_owned()),
                    lane: Some(1),
                    kernel_name: "k1".to_owned(),
                    start_ns: 1200,
                    end_ns: 2100,
                    duration_ns: 900,
                    device_id: 0,
                    stream_id: 8,
                    grid: [1, 1, 1],
                    block: [32, 1, 1],
                    graph_id: 0,
                    graph_node_id: 0,
                    correlation_id: 2,
                },
            ],
            dropped_records: 0,
        };
        assert_eq!(cap.total_gpu_span_ns(), 1100);
    }
}
