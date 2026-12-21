//! Low-level `libcupti.so` runtime `dlopen` bindings, C ABI layouts, `extern "C"` callbacks,
//! and raw activity record collector (domain-agnostic; uses opaque `u64` attribution IDs).

#![allow(non_camel_case_types, non_snake_case)]

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::ffi::{CStr, c_char, c_int, c_uint, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Mutex, OnceLock};

use super::context::CudaContext;
use super::dlopen::{CUcontext, CUgraph, CUgraphExec, DynLib, load_opt_sym, load_sym};
use crate::error::CudaError;

type CUptiResult = c_int;
type CUpti_ActivityKind = c_uint;
type CUpti_ExternalCorrelationKind = c_uint;
type CUpti_CallbackDomain = c_uint;
type CUpti_CallbackId = c_uint;

#[repr(C)]
struct CUpti_SubscriberOpaque {
    _private: [u8; 0],
}
type CUpti_SubscriberHandle = *mut CUpti_SubscriberOpaque;

#[repr(C)]
struct CUgraphNodeOpaque {
    _private: [u8; 0],
}
type CUgraphNode = *mut CUgraphNodeOpaque;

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
const CUPTI_CBID_RESOURCE_GRAPH_DESTROY_STARTING: CUpti_CallbackId = 10;
const CUPTI_CBID_RESOURCE_GRAPH_CLONED: CUpti_CallbackId = 11;
const CUPTI_CBID_RESOURCE_GRAPHNODE_CREATED: CUpti_CallbackId = 13;
const CUPTI_CBID_RESOURCE_GRAPHNODE_DESTROY_STARTING: CUpti_CallbackId = 14;
const CUPTI_CBID_RESOURCE_GRAPHEXEC_CREATED: CUpti_CallbackId = 18;
const CUPTI_CBID_RESOURCE_GRAPHEXEC_DESTROY_STARTING: CUpti_CallbackId = 19;
const CUPTI_CBID_RESOURCE_GRAPHNODE_CLONED: CUpti_CallbackId = 20;

const PERSISTENT_GRAPH_LIFECYCLE_CBIDS: [CUpti_CallbackId; 5] = [
    CUPTI_CBID_RESOURCE_GRAPH_DESTROY_STARTING,
    CUPTI_CBID_RESOURCE_GRAPH_CLONED,
    CUPTI_CBID_RESOURCE_GRAPHNODE_DESTROY_STARTING,
    CUPTI_CBID_RESOURCE_GRAPHEXEC_CREATED,
    CUPTI_CBID_RESOURCE_GRAPHEXEC_DESTROY_STARTING,
];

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

/// Raw GPU kernel activity record decoded from CUPTI activity buffers.
pub(crate) struct RawKernelRecord {
    pub(crate) kernel_name: String,
    pub(crate) start_ns: u64,
    pub(crate) end_ns: u64,
    pub(crate) device_id: u32,
    pub(crate) stream_id: u32,
    pub(crate) grid: [i32; 3],
    pub(crate) block: [i32; 3],
    pub(crate) graph_id: u32,
    pub(crate) graph_node_id: u64,
    pub(crate) correlation_id: u32,
}

/// Raw drained session payload returned by [`end_collection`].
pub(crate) struct RawCuptiCapture {
    pub(crate) hw_trace_active: bool,
    pub(crate) raw_kernels: Vec<RawKernelRecord>,
    pub(crate) corr_to_ext: BTreeMap<u32, u64>,
    pub(crate) graph_node_to_attr: BTreeMap<u64, u64>,
    pub(crate) dropped_records: usize,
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
            cuptiGetResultString: load_sym!(lib, "cuptiGetResultString"),
            cuptiActivityRegisterCallbacks: load_sym!(lib, "cuptiActivityRegisterCallbacks"),
            cuptiActivityEnable: load_sym!(lib, "cuptiActivityEnable"),
            cuptiActivityDisable: load_sym!(lib, "cuptiActivityDisable"),
            cuptiActivityFlushAll: load_sym!(lib, "cuptiActivityFlushAll"),
            cuptiActivityGetNextRecord: load_sym!(lib, "cuptiActivityGetNextRecord"),
            cuptiActivityGetNumDroppedRecords: load_sym!(lib, "cuptiActivityGetNumDroppedRecords"),
            cuptiActivityPushExternalCorrelationId: load_sym!(
                lib,
                "cuptiActivityPushExternalCorrelationId"
            ),
            cuptiActivityPopExternalCorrelationId: load_sym!(
                lib,
                "cuptiActivityPopExternalCorrelationId"
            ),
            cuptiSubscribe: load_sym!(lib, "cuptiSubscribe"),
            cuptiEnableCallback: load_sym!(lib, "cuptiEnableCallback"),
            cuptiGetGraphNodeId: load_sym!(lib, "cuptiGetGraphNodeId"),
            cuptiActivityEnableHWTrace: load_opt_sym!(lib, "cuptiActivityEnableHWTrace"),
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

    fn set_activity(&self, kind: CUpti_ActivityKind, enable: bool) -> CUptiResult {
        if enable {
            // SAFETY: Activity callbacks are registered before enabling any CUPTI activity kind.
            unsafe { (self.cuptiActivityEnable)(kind) }
        } else {
            // SAFETY: Disabling a previously enabled CUPTI activity kind is always valid.
            unsafe { (self.cuptiActivityDisable)(kind) }
        }
    }

    fn set_resource_callback(
        &self,
        subscriber: CUpti_SubscriberHandle,
        cbid: CUpti_CallbackId,
        enable: bool,
    ) -> CUptiResult {
        // SAFETY: `subscriber` is a live `CUpti_SubscriberHandle` created by `cuptiSubscribe`.
        unsafe {
            (self.cuptiEnableCallback)(
                u32::from(enable),
                subscriber,
                CUPTI_CB_DOMAIN_RESOURCE,
                cbid,
            )
        }
    }

    fn get_graph_node_id(&self, node: CUgraphNode) -> Option<u64> {
        if node.is_null() {
            return None;
        }
        let mut node_id: u64 = 0;
        // SAFETY: Non-null `node` comes from a live CUPTI graph callback and `node_id` is a valid out-pointer.
        let rc = unsafe { (self.cuptiGetGraphNodeId)(node, &mut node_id) };
        if rc == CUPTI_SUCCESS && node_id != 0 {
            Some(node_id)
        } else {
            None
        }
    }
}

// ============================================================================
// Process-Global Collector State & Thread-Local Scope Flags
// ============================================================================

#[derive(Clone, Copy)]
struct SendSubscriberHandle(CUpti_SubscriberHandle);

// SAFETY: A CUPTI subscriber handle is process-global and synchronized via `COLLECTOR_STATE`
// and atomic session transitions (`TRACING_STATE`).
unsafe impl Send for SendSubscriberHandle {}

#[derive(Default)]
struct CollectorState {
    callbacks_registered: bool,
    subscriber: Option<SendSubscriberHandle>,
    lifecycle_callbacks_enabled: bool,
    hw_trace_active: bool,
    /// Persistent graph-node ID -> opaque attr ID retained across sessions so already-captured
    /// graphs continue attributing accurately on every replay.
    graph_node_to_attr: BTreeMap<u64, u64>,
    /// Number of live attributed graph nodes currently referencing each opaque `attr_id`.
    attr_node_refcounts: BTreeMap<u64, usize>,
    /// `CUgraph` handle address -> attributed graph-node IDs owned by that graph.
    graph_to_nodes: BTreeMap<usize, Vec<u64>>,
    /// Source `CUgraph` handle address -> cloned `CUgraph` handle addresses produced during instantiation.
    orig_to_cloned_graphs: BTreeMap<usize, Vec<usize>>,
    /// `CUgraphExec` handle address -> owned `CUgraph` handles whose nodes belong to this exec.
    graph_exec_to_graphs: BTreeMap<usize, Vec<usize>>,
    /// `CUgraphExec` handle address -> attributed node IDs attached directly to this exec.
    graph_exec_to_nodes: BTreeMap<usize, Vec<u64>>,
    corr_to_ext: BTreeMap<u32, u64>,
    raw_kernels: Vec<RawKernelRecord>,
    dropped_records: usize,
}

impl CollectorState {
    fn record_node_attr(&mut self, graph_ptr: usize, exec_ptr: usize, node_id: u64, attr_id: u64) {
        if let Some(prev_attr) = self.graph_node_to_attr.insert(node_id, attr_id) {
            if prev_attr != attr_id {
                self.decrement_attr_ref(prev_attr, None);
                *self.attr_node_refcounts.entry(attr_id).or_insert(0) += 1;
            }
        } else {
            *self.attr_node_refcounts.entry(attr_id).or_insert(0) += 1;
        }
        if graph_ptr != 0 {
            self.graph_to_nodes
                .entry(graph_ptr)
                .or_default()
                .push(node_id);
        }
        if exec_ptr != 0 {
            self.graph_exec_to_nodes
                .entry(exec_ptr)
                .or_default()
                .push(node_id);
        }
    }

    fn record_graph_cloned(&mut self, graph_ptr: usize, orig_graph_ptr: usize) {
        if graph_ptr == 0 || orig_graph_ptr == 0 || graph_ptr == orig_graph_ptr {
            return;
        }
        if !self.graph_to_nodes.contains_key(&orig_graph_ptr)
            && !self.orig_to_cloned_graphs.contains_key(&orig_graph_ptr)
        {
            return;
        }
        let cloned = self
            .orig_to_cloned_graphs
            .entry(orig_graph_ptr)
            .or_default();
        if !cloned.contains(&graph_ptr) {
            cloned.push(graph_ptr);
        }
    }

    fn record_node_cloned(
        &mut self,
        graph_ptr: usize,
        orig_graph_ptr: usize,
        exec_ptr: usize,
        orig_id: u64,
        cloned_id: u64,
    ) {
        let Some(&attr_id) = self.graph_node_to_attr.get(&orig_id) else {
            return;
        };
        self.record_node_attr(graph_ptr, exec_ptr, cloned_id, attr_id);
        if graph_ptr != 0 && orig_graph_ptr != 0 && graph_ptr != orig_graph_ptr {
            let cloned = self
                .orig_to_cloned_graphs
                .entry(orig_graph_ptr)
                .or_default();
            if !cloned.contains(&graph_ptr) {
                cloned.push(graph_ptr);
            }
        }
    }

    fn record_graph_exec_created(
        &mut self,
        graph_ptr: usize,
        orig_graph_ptr: usize,
        exec_ptr: usize,
    ) {
        if exec_ptr == 0 {
            return;
        }
        let mut owned = Vec::new();
        if graph_ptr != 0
            && let Some(cloned) = self.orig_to_cloned_graphs.remove(&graph_ptr)
        {
            owned.extend(cloned);
        }
        if orig_graph_ptr != 0
            && orig_graph_ptr != graph_ptr
            && let Some(cloned) = self.orig_to_cloned_graphs.remove(&orig_graph_ptr)
        {
            owned.extend(cloned);
        }
        if owned.is_empty()
            && graph_ptr != 0
            && orig_graph_ptr != 0
            && graph_ptr != orig_graph_ptr
            && self.graph_to_nodes.contains_key(&graph_ptr)
        {
            owned.push(graph_ptr);
        }
        if !owned.is_empty() {
            let entry = self.graph_exec_to_graphs.entry(exec_ptr).or_default();
            for g in owned {
                if !entry.contains(&g) {
                    entry.push(g);
                }
            }
        }
    }

    fn decrement_attr_ref(&mut self, attr_id: u64, orphaned: Option<&mut Vec<u64>>) {
        if let Some(cnt) = self.attr_node_refcounts.get_mut(&attr_id) {
            if *cnt > 1 {
                *cnt -= 1;
                return;
            }
            self.attr_node_refcounts.remove(&attr_id);
            if let Some(out) = orphaned {
                out.push(attr_id);
            }
        }
    }

    fn remove_node(&mut self, node_id: u64, orphaned: &mut Vec<u64>) {
        if let Some(attr_id) = self.graph_node_to_attr.remove(&node_id) {
            self.decrement_attr_ref(attr_id, Some(orphaned));
        }
    }

    fn on_graph_destroy(&mut self, graph_ptr: usize, orphaned: &mut Vec<u64>) {
        if graph_ptr == 0 {
            return;
        }
        if let Some(nodes) = self.graph_to_nodes.remove(&graph_ptr) {
            for node_id in nodes {
                self.remove_node(node_id, orphaned);
            }
        }
        // Only drop unclaimed clone links; instantiated execs already moved their cloned graphs
        // into `graph_exec_to_graphs`.
        self.orig_to_cloned_graphs.remove(&graph_ptr);
    }

    fn on_graph_exec_destroy(&mut self, exec_ptr: usize, orphaned: &mut Vec<u64>) {
        if exec_ptr == 0 {
            return;
        }
        if let Some(nodes) = self.graph_exec_to_nodes.remove(&exec_ptr) {
            for node_id in nodes {
                self.remove_node(node_id, orphaned);
            }
        }
        if let Some(graphs) = self.graph_exec_to_graphs.remove(&exec_ptr) {
            for g in graphs {
                self.on_graph_destroy(g, orphaned);
            }
        }
    }
}

const SESSION_IDLE: u8 = 0;
const SESSION_STARTING: u8 = 1;
const SESSION_ACTIVE: u8 = 2;

static TRACING_STATE: AtomicU8 = AtomicU8::new(SESSION_IDLE);
static COLLECTOR_STATE: OnceLock<Mutex<CollectorState>> = OnceLock::new();
static ATTR_PRUNE_HOOK: OnceLock<fn(&[u64])> = OnceLock::new();

pub(crate) fn register_attr_prune_hook(hook: fn(&[u64])) {
    let _ = ATTR_PRUNE_HOOK.set(hook);
}

/// Returns the number of currently tracked attributed CUDA Graph nodes retained in memory.
pub(crate) fn live_attributed_graph_nodes() -> usize {
    let Some(lock) = COLLECTOR_STATE.get() else {
        return 0;
    };
    lock.lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .graph_node_to_attr
        .len()
}

thread_local! {
    static ACTIVE_ATTR_ID: RefCell<Option<u64>> = const { RefCell::new(None) };
    static IN_GRAPH_CAPTURE: RefCell<bool> = const { RefCell::new(false) };
}

fn collector_mutex() -> &'static Mutex<CollectorState> {
    COLLECTOR_STATE.get_or_init(|| Mutex::new(CollectorState::default()))
}

/// Fast-path relaxed atomic check (`false` by default = zero CUPTI overhead).
#[inline]
pub(crate) fn is_tracing_active() -> bool {
    TRACING_STATE.load(Ordering::Relaxed) == SESSION_ACTIVE
}

/// Marks the current thread as inside `cuStreamBeginCapture` .. `cuStreamEndCapture`.
pub(super) struct GraphCaptureFlagGuard {
    prev: bool,
}

impl GraphCaptureFlagGuard {
    pub(super) fn enter() -> Self {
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

/// RAII low-level correlation/graph-node scope guard bound to opaque `attr_id`.
pub(crate) struct RawCallScopeGuard {
    prev_attr_id: Option<u64>,
    pushed_ext: bool,
}

impl RawCallScopeGuard {
    pub(crate) fn enter(attr_id: u64) -> Self {
        let prev_attr_id = ACTIVE_ATTR_ID.with(|cell| cell.borrow_mut().replace(attr_id));
        let capturing = IN_GRAPH_CAPTURE.with(|cell| *cell.borrow());
        let mut pushed_ext = false;
        if !capturing && let Ok(lib) = CuptiLib::load() {
            // SAFETY: `attr_id` is an arbitrary 64-bit correlation ID pushed on the active thread;
            // matching pop is guaranteed by `RawCallScopeGuard::drop`.
            let rc = unsafe {
                (lib.cuptiActivityPushExternalCorrelationId)(
                    CUPTI_EXTERNAL_CORRELATION_KIND_CUSTOM0,
                    attr_id,
                )
            };
            if rc == CUPTI_SUCCESS {
                pushed_ext = true;
            }
        }
        Self {
            prev_attr_id,
            pushed_ext,
        }
    }
}

impl Drop for RawCallScopeGuard {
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
        ACTIVE_ATTR_ID.with(|cell| {
            *cell.borrow_mut() = self.prev_attr_id;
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
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if buffer.is_null() {
            if !size.is_null() {
                // SAFETY: `size` is a valid non-null out-pointer provided by CUPTI.
                unsafe {
                    *size = 0;
                }
            }
            return;
        }
        let boxed: Box<[u64]> = vec![0u64; ACTIVITY_BUF_WORDS].into_boxed_slice();
        let byte_len = ACTIVITY_BUF_WORDS * std::mem::size_of::<u64>();
        let raw_ptr = Box::into_raw(boxed) as *mut u8;
        // SAFETY: `buffer` was checked non-null above and is a valid out-pointer provided by CUPTI.
        unsafe {
            *buffer = raw_ptr;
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
    }));
}

extern "C" fn cupti_buffer_completed(
    ctx: CUcontext,
    stream_id: u32,
    buffer: *mut u8,
    size: usize,
    valid_size: usize,
) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        cupti_buffer_completed_inner(ctx, stream_id, buffer, size, valid_size);
    }));
}

fn cupti_buffer_completed_inner(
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
                // SAFETY: `kind == CUPTI_ACTIVITY_KIND_EXTERNAL_CORRELATION` guarantees layout match.
                let ext = unsafe { &*ext_ptr };
                if ext.externalKind == CUPTI_EXTERNAL_CORRELATION_KIND_CUSTOM0 {
                    local_corrs.push((ext.correlationId, ext.externalId));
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
        let mut st = collector_mutex()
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
    let expected_bytes = ACTIVITY_BUF_WORDS * std::mem::size_of::<u64>();
    if buffer.is_null()
        || size != expected_bytes
        || !(buffer as usize).is_multiple_of(std::mem::align_of::<u64>())
    {
        return;
    }
    let slice_ptr = std::ptr::slice_from_raw_parts_mut(buffer as *mut u64, ACTIVITY_BUF_WORDS);
    // SAFETY: `buffer` was allocated by `cupti_buffer_requested` via `Box<[u64]>` with exact
    // length `ACTIVITY_BUF_WORDS` and matching alignment (`align_of::<u64>()`).
    let _reclaimed = unsafe { Box::from_raw(slice_ptr) };
}

extern "C" fn cupti_resource_callback(
    userdata: *mut c_void,
    domain: CUpti_CallbackDomain,
    cbid: CUpti_CallbackId,
    cbdata: *const c_void,
) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        cupti_resource_callback_inner(userdata, domain, cbid, cbdata);
    }));
}

fn cupti_resource_callback_inner(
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
    // whose `resourceDescriptor` holds `*const CUpti_GraphData` for graph/node/exec callbacks.
    let graph_data_ptr = unsafe { (*(cbdata as *const CUpti_ResourceData)).resourceDescriptor }
        as *const CUpti_GraphData;
    if graph_data_ptr.is_null() {
        return;
    }
    // SAFETY: Non-null `graph_data_ptr` points to a valid `CUpti_GraphData` for this callback.
    let gd = unsafe { &*graph_data_ptr };
    let graph_ptr = gd.graph as usize;
    let orig_graph_ptr = gd.originalGraph as usize;
    let exec_ptr = gd.graphExec as usize;

    let mut orphaned_attrs: Vec<u64> = Vec::new();
    match cbid {
        CUPTI_CBID_RESOURCE_GRAPHNODE_CREATED => {
            if let Some(attr_id) = ACTIVE_ATTR_ID.with(|cell| *cell.borrow())
                && let Some(node_id) = lib.get_graph_node_id(gd.node)
            {
                let mut st = collector_mutex()
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                st.record_node_attr(graph_ptr, exec_ptr, node_id, attr_id);
            }
        }
        CUPTI_CBID_RESOURCE_GRAPHNODE_CLONED => {
            if let (Some(orig_id), Some(cloned_id)) = (
                lib.get_graph_node_id(gd.originalNode),
                lib.get_graph_node_id(gd.node),
            ) {
                let mut st = collector_mutex()
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                st.record_node_cloned(graph_ptr, orig_graph_ptr, exec_ptr, orig_id, cloned_id);
            }
        }
        CUPTI_CBID_RESOURCE_GRAPH_CLONED => {
            let mut st = collector_mutex()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            st.record_graph_cloned(graph_ptr, orig_graph_ptr);
        }
        CUPTI_CBID_RESOURCE_GRAPHEXEC_CREATED => {
            let mut st = collector_mutex()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            st.record_graph_exec_created(graph_ptr, orig_graph_ptr, exec_ptr);
        }
        CUPTI_CBID_RESOURCE_GRAPHNODE_DESTROY_STARTING => {
            if let Some(node_id) = lib.get_graph_node_id(gd.node) {
                let mut st = collector_mutex()
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                st.remove_node(node_id, &mut orphaned_attrs);
            }
        }
        CUPTI_CBID_RESOURCE_GRAPH_DESTROY_STARTING => {
            let mut st = collector_mutex()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            st.on_graph_destroy(graph_ptr, &mut orphaned_attrs);
        }
        CUPTI_CBID_RESOURCE_GRAPHEXEC_DESTROY_STARTING => {
            let mut st = collector_mutex()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            st.on_graph_exec_destroy(exec_ptr, &mut orphaned_attrs);
        }
        _ => {}
    }

    // Invoke `ATTR_TABLE` prune strictly AFTER releasing `collector_mutex()` (no nested locks)
    // and only when no session is actively capturing eager records.
    if !orphaned_attrs.is_empty()
        && !is_tracing_active()
        && let Some(&prune) = ATTR_PRUNE_HOOK.get()
    {
        prune(&orphaned_attrs);
    }
}

// ============================================================================
// Low-Level Session Control
// ============================================================================

struct CuptiSetupGuard {
    lib: Option<&'static CuptiLib>,
    subscriber: Option<CUpti_SubscriberHandle>,
    hw_on: bool,
    node_cb_on: bool,
    clone_cb_on: bool,
    ext_on: bool,
    drv_on: bool,
    rt_on: bool,
    armed: bool,
}

impl CuptiSetupGuard {
    fn new() -> Self {
        Self {
            lib: None,
            subscriber: None,
            hw_on: false,
            node_cb_on: false,
            clone_cb_on: false,
            ext_on: false,
            drv_on: false,
            rt_on: false,
            armed: true,
        }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for CuptiSetupGuard {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        if let Some(lib) = self.lib {
            if self.rt_on {
                let _ = lib.set_activity(CUPTI_ACTIVITY_KIND_RUNTIME, false);
            }
            if self.drv_on {
                let _ = lib.set_activity(CUPTI_ACTIVITY_KIND_DRIVER, false);
            }
            if self.ext_on {
                let _ = lib.set_activity(CUPTI_ACTIVITY_KIND_EXTERNAL_CORRELATION, false);
            }
            if let Some(subscriber) = self.subscriber {
                if self.clone_cb_on {
                    let _ = lib.set_resource_callback(
                        subscriber,
                        CUPTI_CBID_RESOURCE_GRAPHNODE_CLONED,
                        false,
                    );
                }
                if self.node_cb_on {
                    let _ = lib.set_resource_callback(
                        subscriber,
                        CUPTI_CBID_RESOURCE_GRAPHNODE_CREATED,
                        false,
                    );
                }
            }
            if self.hw_on
                && let Some(enable_hw) = lib.cuptiActivityEnableHWTrace
            {
                // SAFETY: Roll back HES hardware trace activation on partial failure.
                let _ = unsafe { enable_hw(0) };
            }
        }
        TRACING_STATE.store(SESSION_IDLE, Ordering::Release);
    }
}

/// Starts CUPTI activity and graph-node callback collection on `ctx`.
/// Returns `Ok(true)` if Blackwell HES hardware timestamps were enabled, `Ok(false)` for software timestamps.
pub(crate) fn begin_collection(ctx: &CudaContext) -> Result<bool, CudaError> {
    if TRACING_STATE
        .compare_exchange(
            SESSION_IDLE,
            SESSION_STARTING,
            Ordering::AcqRel,
            Ordering::Acquire,
        )
        .is_err()
    {
        return Err(CudaError::caller_api(
            "CuptiSession::start",
            "inactive CUPTI trace session",
            "already active",
            "nested or concurrent CUPTI trace sessions are not supported",
        ));
    }
    let mut setup = CuptiSetupGuard::new();

    ctx.bind_current()?;
    let lib = CuptiLib::load()?;
    setup.lib = Some(lib);

    let (sm_major, _) = ctx.compute_capability();
    let (existing_sub, already_registered, lifecycle_on) = {
        let st = collector_mutex()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        (
            st.subscriber,
            st.callbacks_registered,
            st.lifecycle_callbacks_enabled,
        )
    };

    if !already_registered {
        // SAFETY: `cupti_buffer_requested` and `cupti_buffer_completed` are static `extern "C"`
        // callbacks matching CUPTI's buffer callback signatures.
        let rc = unsafe {
            (lib.cuptiActivityRegisterCallbacks)(cupti_buffer_requested, cupti_buffer_completed)
        };
        lib.check(rc, "cuptiActivityRegisterCallbacks")?;
        let mut st = collector_mutex()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        st.callbacks_registered = true;
    }

    let subscriber: CUpti_SubscriberHandle = match existing_sub {
        Some(sub) => sub.0,
        None => {
            let mut sub: CUpti_SubscriberHandle = std::ptr::null_mut();
            // SAFETY: `sub` is a valid out-pointer and `cupti_resource_callback` is a static callback.
            let rc = unsafe {
                (lib.cuptiSubscribe)(&mut sub, cupti_resource_callback, std::ptr::null_mut())
            };
            lib.check(rc, "cuptiSubscribe")?;
            let mut st = collector_mutex()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            st.subscriber = Some(SendSubscriberHandle(sub));
            sub
        }
    };
    setup.subscriber = Some(subscriber);

    // Enable persistent graph/node/exec destroy callbacks once so `swap_graph` and `Engine::drop`
    // prune destroyed graph-node attributions even between CUPTI sessions.
    if !lifecycle_on {
        for cbid in PERSISTENT_GRAPH_LIFECYCLE_CBIDS {
            let rc = lib.set_resource_callback(subscriber, cbid, true);
            lib.check(rc, &format!("cuptiEnableCallback(resource_cbid={cbid})"))?;
        }
        let mut st = collector_mutex()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        st.lifecycle_callbacks_enabled = true;
    }

    let mut hw_trace_active = false;
    if sm_major >= 10
        && let Some(enable_hw) = lib.cuptiActivityEnableHWTrace
    {
        // SAFETY: CUDA driver is initialized via `ctx`; `1` requests HES hardware timestamps.
        let rc = unsafe { enable_hw(1) };
        if rc == CUPTI_SUCCESS {
            hw_trace_active = true;
            setup.hw_on = true;
        }
    }

    let rc_node =
        lib.set_resource_callback(subscriber, CUPTI_CBID_RESOURCE_GRAPHNODE_CREATED, true);
    lib.check(rc_node, "cuptiEnableCallback(GRAPHNODE_CREATED)")?;
    setup.node_cb_on = true;

    let rc_clone =
        lib.set_resource_callback(subscriber, CUPTI_CBID_RESOURCE_GRAPHNODE_CLONED, true);
    lib.check(rc_clone, "cuptiEnableCallback(GRAPHNODE_CLONED)")?;
    setup.clone_cb_on = true;

    let rc_ext = lib.set_activity(CUPTI_ACTIVITY_KIND_EXTERNAL_CORRELATION, true);
    lib.check(rc_ext, "cuptiActivityEnable(EXTERNAL_CORRELATION)")?;
    setup.ext_on = true;

    let rc_drv = lib.set_activity(CUPTI_ACTIVITY_KIND_DRIVER, true);
    lib.check(rc_drv, "cuptiActivityEnable(DRIVER)")?;
    setup.drv_on = true;

    let rc_rt = lib.set_activity(CUPTI_ACTIVITY_KIND_RUNTIME, true);
    lib.check(rc_rt, "cuptiActivityEnable(RUNTIME)")?;
    setup.rt_on = true;

    let rc_kern = lib.set_activity(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL, true);
    lib.check(rc_kern, "cuptiActivityEnable(CONCURRENT_KERNEL)")?;

    {
        let mut st = collector_mutex()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        st.hw_trace_active = hw_trace_active;
        st.corr_to_ext.clear();
        st.raw_kernels.clear();
        st.dropped_records = 0;
    }

    TRACING_STATE.store(SESSION_ACTIVE, Ordering::Release);
    setup.disarm();
    Ok(hw_trace_active)
}

/// Flushes pending CUPTI activity buffers, disables collection, and drains raw records.
pub(crate) fn end_collection(ctx: &CudaContext) -> Result<RawCuptiCapture, CudaError> {
    if TRACING_STATE
        .compare_exchange(
            SESSION_ACTIVE,
            SESSION_IDLE,
            Ordering::AcqRel,
            Ordering::Acquire,
        )
        .is_err()
    {
        return Err(CudaError::caller_api(
            "CuptiSession::finish",
            "active CUPTI trace session",
            "inactive",
            "end_cupti_trace called without an active begin_cupti_trace session",
        ));
    }
    ctx.bind_current()?;
    let lib = CuptiLib::load()?;

    // SAFETY: Force-flushes all buffered CUPTI records synchronously through `cupti_buffer_completed`.
    let flush_rc = unsafe { (lib.cuptiActivityFlushAll)(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED) };

    let _ = lib.set_activity(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL, false);
    let _ = lib.set_activity(CUPTI_ACTIVITY_KIND_RUNTIME, false);
    let _ = lib.set_activity(CUPTI_ACTIVITY_KIND_DRIVER, false);
    let _ = lib.set_activity(CUPTI_ACTIVITY_KIND_EXTERNAL_CORRELATION, false);

    let (subscriber_opt, was_hw_trace) = {
        let st = collector_mutex()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        (st.subscriber, st.hw_trace_active)
    };
    if was_hw_trace && let Some(enable_hw) = lib.cuptiActivityEnableHWTrace {
        // SAFETY: Disables Blackwell HES hardware trace so tracing returns to zero overhead.
        let _ = unsafe { enable_hw(0) };
    }
    if let Some(sub) = subscriber_opt {
        let _ = lib.set_resource_callback(sub.0, CUPTI_CBID_RESOURCE_GRAPHNODE_CREATED, false);
        let _ = lib.set_resource_callback(sub.0, CUPTI_CBID_RESOURCE_GRAPHNODE_CLONED, false);
    }

    lib.check(flush_rc, "cuptiActivityFlushAll")?;

    let mut st = collector_mutex()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    Ok(RawCuptiCapture {
        hw_trace_active: st.hw_trace_active,
        raw_kernels: std::mem::take(&mut st.raw_kernels),
        corr_to_ext: std::mem::take(&mut st.corr_to_ext),
        graph_node_to_attr: st.graph_node_to_attr.clone(),
        dropped_records: st.dropped_records,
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
    fn collector_state_prunes_nodes_on_graph_and_graph_exec_destroy() {
        let mut st = CollectorState::default();
        let orig_graph = 0x1000usize;
        let cloned_graph = 0x2000usize;
        let exec = 0x3000usize;

        st.record_node_attr(orig_graph, 0, 10, 100);
        st.record_node_attr(orig_graph, 0, 11, 101);
        st.record_graph_cloned(cloned_graph, orig_graph);
        st.record_node_cloned(cloned_graph, orig_graph, 0, 10, 20);
        st.record_node_cloned(cloned_graph, orig_graph, 0, 11, 21);
        st.record_graph_exec_created(orig_graph, 0, exec);
        assert_eq!(st.graph_node_to_attr.len(), 4);
        assert_eq!(st.attr_node_refcounts.get(&100), Some(&2));
        assert_eq!(st.attr_node_refcounts.get(&101), Some(&2));

        // Destroying the capture `CUgraph` immediately after instantiation removes only original
        // nodes and leaves cloned executable nodes live for replay.
        let mut orphaned = Vec::new();
        st.on_graph_destroy(orig_graph, &mut orphaned);
        assert!(orphaned.is_empty());
        assert_eq!(st.graph_node_to_attr.len(), 2);
        assert_eq!(st.graph_node_to_attr.get(&20), Some(&100));
        assert_eq!(st.graph_node_to_attr.get(&21), Some(&101));

        // Destroying `CUgraphExec` on `swap_graph` prunes all cloned nodes and reports both
        // attribution IDs as orphaned for immediate `ATTR_TABLE` cleanup.
        st.on_graph_exec_destroy(exec, &mut orphaned);
        orphaned.sort_unstable();
        assert_eq!(orphaned, vec![100, 101]);
        assert!(st.graph_node_to_attr.is_empty());
        assert!(st.attr_node_refcounts.is_empty());
        assert!(st.graph_to_nodes.is_empty());
        assert!(st.graph_exec_to_graphs.is_empty());
        assert!(st.graph_exec_to_nodes.is_empty());
    }
}
