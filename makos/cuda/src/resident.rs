//! Long-lived resident GPU assets (`ResidentResources`): bound/derived weights,
//! permanent fixed-address CUDA VMM state pools, persistent carry buffers, and
//! `VeriCache` external-VMM `PageLedger` sessions.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use makos_pool::{
    CopyPlan, FetchedBlob, PagedFrameLayout, StateSpec, align_frame_size, fetch_host_blob,
    publish_host_blob,
};
use makos_step::{
    BufferKind, CallArg, DType, LaunchTarget, ProgramKind, StateDecl, StateKind, StepGraph,
    TopologyDecl, VerifiedStepGraph, WeightBind,
};
use sha2::{Digest, Sha256};
use vericache::{
    CascadeTiering, ComputeStreamId, ComputeSyncToken, CpuOnlyRuntime, CudaRuntime, DefaultPolicy,
    GpuConfig, HitLocation, LruEviction, NoTransport, NvmeConfig, ObjectKey, PageLedger,
    ProbeAllPeers, ReadHit, StorageConfig, VeriCache,
};

use crate::error::{CudaError, cache_error, pool_error};
use crate::memory::{CudaEvent, CudaStream, DeviceBuffer, VmmStateLayout, VmmStatePool};
use crate::sys::CudaContext;
use crate::tensors::{
    RankAssignment, Tensors, WeightStagingPool, load_weight_bind_to_device_with_staging,
};

/// Physical capacity sizing for persistent VMM state pools.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StatePoolCapacity {
    /// Total pages for every `StateKind::Paged` state (shared page index space).
    pub total_pages: u32,
    /// Total per-sequence slots for every `StateKind::PerSeq` state (slot 0 permanently reserved).
    pub total_slots: u32,
}

impl StatePoolCapacity {
    /// Creates a state pool capacity specification.
    pub const fn new(total_pages: u32, total_slots: u32) -> Self {
        Self {
            total_pages,
            total_slots,
        }
    }
}

/// Resident GPU weight buffer together with its static declaration for `swap_graph` checks.
pub struct ResidentWeight {
    pub buffer: DeviceBuffer,
    pub dtype: DType,
    pub size_bytes: u64,
    pub bind: Option<WeightBind>,
    pub export: bool,
}

struct TransferLane {
    pre_copy_event: CudaEvent,
    post_copy_event: CudaEvent,
    stream: CudaStream,
}

struct CacheSessionGuard<'a>(&'a AtomicBool);

impl Drop for CacheSessionGuard<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

/// Configuration for opening a [`ResidentCacheSession`] backed by `VeriCache` directly over
/// [`ResidentResources`]'s permanent fixed-address VMM paged pool.
#[must_use]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResidentCacheConfig {
    /// Host DRAM frame capacity (must be `>= 1`).
    pub dram_frames: u32,
    /// Optional local NVMe directory for `O_DIRECT` spill/promotion.
    pub nvme_dir: Option<PathBuf>,
    /// Local NVMe frame capacity (used when `nvme_dir` is `Some`).
    pub nvme_frames: u32,
    /// Per-session `VeriCache` version quota carved from the process shard allocator.
    pub version_quota: u64,
}

impl ResidentCacheConfig {
    /// Default minimal ephemeral session for single-turn, batched, or span-diff execution.
    pub fn ephemeral() -> Self {
        Self {
            dram_frames: 2,
            nvme_dir: None,
            nvme_frames: 0,
            version_quota: 1 << 24,
        }
    }

    /// Creates a multi-tier session configuration with `dram_frames` Host DRAM frames.
    pub fn new(dram_frames: u32) -> Self {
        Self {
            dram_frames: dram_frames.max(1),
            nvme_dir: None,
            nvme_frames: 0,
            version_quota: 1 << 24,
        }
    }

    /// Attaches a local NVMe tier (`nvme_frames` frames under `nvme_dir`).
    pub fn with_nvme(mut self, nvme_dir: impl Into<PathBuf>, nvme_frames: u32) -> Self {
        self.nvme_dir = Some(nvme_dir.into());
        self.nvme_frames = nvme_frames;
        self
    }

    /// Overrides the per-session `VeriCache` version quota.
    pub fn with_version_quota(mut self, version_quota: u64) -> Self {
        self.version_quota = version_quota.max(1);
        self
    }
}

type GpuVeriCache<'v> =
    VeriCache<'v, NoTransport, LruEviction, CascadeTiering, ProbeAllPeers, CudaRuntime>;
type CpuVeriCache<'v> =
    VeriCache<'v, NoTransport, LruEviction, CascadeTiering, ProbeAllPeers, CpuOnlyRuntime>;

enum SessionBackend<'c, 'v> {
    Gpu(&'c mut GpuVeriCache<'v>),
    Cpu(&'c mut CpuVeriCache<'v>),
}

/// Non-generic scoped `VeriCache` session bound directly to [`ResidentResources`]'s permanent
/// VMM paged pool (zero `CudaRuntime` leakage into upper crates).
///
/// Exposes `&mut dyn vericache::PageLedger` for unified `makos-pool` page management alongside
/// immutable Host DRAM frame helpers for independent `PerSeq` recurrent state slots.
pub struct ResidentCacheSession<'r, 'c, 'v> {
    resident: &'r ResidentResources,
    backend: SessionBackend<'c, 'v>,
}

impl ResidentCacheSession<'_, '_, '_> {
    /// Returns a mutable object-safe [`PageLedger`] view for `makos_pool::Pool` operations.
    pub fn ledger(&mut self) -> &mut dyn PageLedger {
        match &mut self.backend {
            SessionBackend::Gpu(cache) => *cache,
            SessionBackend::Cpu(cache) => *cache,
        }
    }

    /// Returns a shared object-safe [`PageLedger`] view.
    pub fn ledger_ref(&self) -> &dyn PageLedger {
        match &self.backend {
            SessionBackend::Gpu(cache) => *cache,
            SessionBackend::Cpu(cache) => *cache,
        }
    }

    /// Frame byte size of the active `VeriCache` session.
    pub fn frame_size(&self) -> usize {
        self.ledger_ref().frame_size()
    }

    /// Metadata-only local tier probe across GPU VRAM / Host DRAM / Local NVMe.
    pub fn probe_local(&self, keys: &[ObjectKey]) -> Vec<Option<HitLocation>> {
        self.ledger_ref().probe_local(keys)
    }

    /// Registers `engine`'s primary compute lane (`lane 0`) with this session's `PageLedger`
    /// without exposing raw `CUstream` handles outside `makos-cuda`.
    pub fn register_engine_compute_stream(
        &mut self,
        engine: &crate::Engine,
    ) -> Result<ComputeStreamId, CudaError> {
        if !std::ptr::eq(engine.resident(), self.resident) {
            return Err(CudaError::caller_api(
                "ResidentCacheSession::register_engine_compute_stream",
                "Engine sharing this session's ResidentResources",
                "Engine bound to a different ResidentResources instance",
                "cannot register a compute stream from an unrelated Engine onto this cache session",
            ));
        }
        let raw_stream = engine.primary_compute_stream_raw();
        self.ledger()
            .register_compute_stream(raw_stream)
            .map_err(cache_error)
    }

    /// Records a compute-lane completion watermark token on `stream` for read-retirement fencing.
    pub fn record_engine_compute_sync(
        &mut self,
        stream: ComputeStreamId,
    ) -> Result<ComputeSyncToken, CudaError> {
        self.ledger()
            .record_compute_sync(stream)
            .map_err(cache_error)
    }

    /// Cascades all cold GPU VRAM pages to Host DRAM / NVMe and zeroes specified VMM pages and
    /// `PerSeq` state slots on the dedicated transfer stream.
    ///
    /// Enforces a mandatory safety interlock: if any GPU page remains pinned or un-evicted after
    /// `evict_cold` + `poll_and_reap` (`free_pages != total_pages`), returns `CudaDriver` error
    /// and refuses to zero any GPU VMM memory.
    pub fn evict_all_cold_pages_and_wipe_vmm(
        &mut self,
        wipe_pages: &[u32],
        wipe_slot: Option<u32>,
        per_seq_states: &[&str],
    ) -> Result<usize, CudaError> {
        let total_gpu_pages = self.ledger_ref().total_pages();
        let evicted = self
            .ledger()
            .evict_cold(total_gpu_pages as usize)
            .map_err(cache_error)?;
        let _ = self.ledger().poll_and_reap().map_err(cache_error)?;
        let free_after = self.ledger_ref().free_pages();
        if free_after != total_gpu_pages {
            return Err(CudaError::cuda_driver(
                "ResidentCacheSession::evict_all_cold_pages_and_wipe_vmm",
                format!("all {total_gpu_pages} GPU pages evicted before VMM wipe"),
                format!(
                    "{free_after} free pages ({} still resident/pinned)",
                    total_gpu_pages.saturating_sub(free_after)
                ),
                "refusing to zero GPU VMM pages while VeriCache frames remain pinned or un-evicted",
            ));
        }
        if !wipe_pages.is_empty() && self.resident.paged_pool().is_none() {
            return Err(CudaError::caller_api(
                "ResidentCacheSession::evict_all_cold_pages_and_wipe_vmm",
                "empty wipe_pages for unpaged ResidentResources",
                format!("{} page ids", wipe_pages.len()),
                "cannot wipe paged VMM pages when ResidentResources has no paged pool",
            ));
        }
        if wipe_slot.is_some() {
            for &state_name in per_seq_states {
                if !self.resident.states.contains_key(state_name) {
                    return Err(CudaError::caller_api(
                        format!("evict_all_cold_pages_and_wipe_vmm({state_name})"),
                        "declared resident PerSeq state name",
                        state_name,
                        "PerSeq state not found in ResidentResources",
                    ));
                }
            }
        }
        self.resident.with_transfer_stream(|stream| {
            if let Some(paged) = self.resident.paged_pool() {
                for &pid in wipe_pages {
                    paged.zero_page_async(pid, stream)?;
                }
            }
            if let Some(sid) = wipe_slot {
                for &state_name in per_seq_states {
                    if let Some(pool) = self.resident.states.get(state_name) {
                        pool.zero_slot_async(sid, stream)?;
                    }
                }
            }
            stream.synchronize()
        })?;
        Ok(evicted)
    }

    /// Publishes one `PerSeq` recurrent state slot into immutable `VeriCache` Host DRAM frames.
    pub fn publish_per_seq_slot(
        &mut self,
        state_name: &str,
        slot_id: u32,
        keys: &[ObjectKey],
    ) -> Result<usize, CudaError> {
        let pool = self.resident.states.get(state_name).ok_or_else(|| {
            CudaError::caller_api(
                format!("publish_per_seq_slot({state_name})"),
                "declared resident PerSeq state name",
                state_name,
                "PerSeq state not found in ResidentResources",
            )
        })?;
        let payload = pool.read_slot_to_host(slot_id)?;
        let published = match &mut self.backend {
            SessionBackend::Gpu(cache) => publish_host_blob(cache, keys, &payload),
            SessionBackend::Cpu(cache) => publish_host_blob(cache, keys, &payload),
        }
        .map_err(pool_error)?;
        Ok(published)
    }

    /// Reads one `PerSeq` recurrent state blob from `VeriCache` Host DRAM / NVMe frames into
    /// host memory without requiring an allocated GPU destination slot yet.
    pub fn fetch_per_seq_slot_bytes(
        &mut self,
        state_name: &str,
        keys: &[ObjectKey],
    ) -> Result<Option<FetchedBlob>, CudaError> {
        let pool = self.resident.states.get(state_name).ok_or_else(|| {
            CudaError::caller_api(
                format!("fetch_per_seq_slot_bytes({state_name})"),
                "declared resident PerSeq state name",
                state_name,
                "PerSeq state not found in ResidentResources",
            )
        })?;
        let (_, slot_bytes) = pool.slot_span(0)?;
        let fetched = match &mut self.backend {
            SessionBackend::Gpu(cache) => fetch_host_blob(cache, keys, slot_bytes),
            SessionBackend::Cpu(cache) => fetch_host_blob(cache, keys, slot_bytes),
        }
        .map_err(pool_error)?;
        Ok(fetched)
    }

    /// Uploads previously fetched `PerSeq` host bytes into `dst_slot_id`.
    ///
    /// Synchronizes the dedicated transfer stream first so any prior asynchronous slot zero-fill
    /// from [`crate::Engine::apply_copy_plan_async`] completes before host bytes are written.
    pub fn write_per_seq_slot_bytes(
        &self,
        state_name: &str,
        dst_slot_id: u32,
        bytes: &[u8],
    ) -> Result<(), CudaError> {
        let pool = self.resident.states.get(state_name).ok_or_else(|| {
            CudaError::caller_api(
                format!("write_per_seq_slot_bytes({state_name})"),
                "declared resident PerSeq state name",
                state_name,
                "PerSeq state not found in ResidentResources",
            )
        })?;
        self.resident.sync_transfer_stream()?;
        pool.write_slot_slice_from_host(dst_slot_id, 0, bytes)
    }

    /// Hydrates one `PerSeq` recurrent state slot from `VeriCache` Host DRAM / NVMe frames
    /// directly into `dst_slot_id`. Returns `Ok(None)` if any chunk is absent.
    pub fn hydrate_per_seq_slot(
        &mut self,
        state_name: &str,
        dst_slot_id: u32,
        keys: &[ObjectKey],
    ) -> Result<Option<Vec<ReadHit>>, CudaError> {
        let Some(blob) = self.fetch_per_seq_slot_bytes(state_name, keys)? else {
            return Ok(None);
        };
        self.write_per_seq_slot_bytes(state_name, dst_slot_id, &blob.bytes)?;
        Ok(Some(blob.hits))
    }
}

/// Long-lived resident GPU assets preserved untouched across `swap_graph` profile hot swaps.
///
/// `ResidentResources` is `Send + Sync` (synchronizing transfer-stream operations internally)
/// so callers holding an `Arc<ResidentResources>` can overlap `VeriCache` hydration / `CopyPlan`
/// transfers on the dedicated transfer stream with concurrent compute submission on `Engine`.
pub struct ResidentResources {
    // Drop order matters: drain and destroy `transfer` streams/events BEFORE freeing weights,
    // carry buffers, or unmapping fixed-address VMM state pools, and release `ctx` last.
    transfer: Mutex<TransferLane>,
    cache_session_active: AtomicBool,
    weights: BTreeMap<String, ResidentWeight>,
    paged_pool: Option<VmmStatePool>,
    paged_plane_names: BTreeSet<String>,
    states: BTreeMap<String, VmmStatePool>,
    state_decls: BTreeMap<String, StateDecl>,
    topology: TopologyDecl,
    carry: BTreeMap<String, (DeviceBuffer, DType, u64, bool)>,
    derive_once_digest: [u8; 32],
    has_derive_programs: bool,
    has_weight_dependent_once: bool,
    ctx: Arc<CudaContext>,
}

impl Drop for ResidentResources {
    fn drop(&mut self) {
        if let Ok(lane) = self.transfer.lock() {
            let _ = lane.stream.synchronize();
        }
    }
}

impl ResidentResources {
    /// Allocates permanent VMM state pools, resident weight buffers, and carry buffers, and
    /// streams all directly bound weights (`BufferKind::Weight { bind: Some(..) }`) via
    /// multi-threaded `pread` + reusable NUMA-pinned double-buffered H2D.
    ///
    /// Derived weights (`bind: None`) and `Once` initializations are populated right after by
    /// [`crate::Engine::load`].
    pub(crate) fn allocate_and_load_bound_weights(
        ctx: Arc<CudaContext>,
        verified: &VerifiedStepGraph,
        state_caps: &StatePoolCapacity,
        tensors: &dyn Tensors,
        ranks: &RankAssignment,
    ) -> Result<Self, CudaError> {
        let graph = verified.graph();
        let effective_ranks = ranks.for_topology(&graph.topology)?;
        let transfer_stream = CudaStream::new(Arc::clone(&ctx))?;
        let pre_copy_event = CudaEvent::new(Arc::clone(&ctx))?;
        let post_copy_event = CudaEvent::new(Arc::clone(&ctx))?;

        // 1. Allocate permanent fixed-address CUDA VMM state pools (never remapped at runtime):
        //    all Paged states are packed into one Page-First merged frame pool (128 B planes,
        //    4096 B frames), while PerSeq and Fixed states retain dedicated VMM pools.
        let mut states = BTreeMap::new();
        let mut state_decls = BTreeMap::new();
        let mut paged_specs = Vec::new();
        let mut paged_plane_names = BTreeSet::new();
        for (name, decl) in &graph.states {
            state_decls.insert(name.clone(), decl.clone());
            match decl.kind {
                StateKind::Paged {
                    bytes_per_token,
                    tokens_per_page,
                } => {
                    paged_plane_names.insert(name.clone());
                    paged_specs.push(StateSpec::Paged {
                        name: name.clone(),
                        bytes_per_token,
                        tokens_per_page,
                    });
                }
                StateKind::PerSeq { .. } | StateKind::Fixed { .. } => {
                    let pool = VmmStatePool::allocate(
                        Arc::clone(&ctx),
                        name.clone(),
                        decl.kind.clone(),
                        state_caps.total_pages,
                        state_caps.total_slots,
                    )?;
                    states.insert(name.clone(), pool);
                }
            }
        }
        let paged_pool = if paged_specs.is_empty() {
            None
        } else {
            let layout = PagedFrameLayout::from_specs(&paged_specs)
                .map_err(|err| {
                    CudaError::verify(
                        "states.paged",
                        "valid merged Page-First state layout",
                        err.to_string(),
                        "failed to compute merged Page-First layout for Paged states",
                    )
                })?
                .ok_or_else(|| {
                    CudaError::verify(
                        "states.paged",
                        "non-empty PagedFrameLayout",
                        "None",
                        "missing PagedFrameLayout for non-empty Paged state set",
                    )
                })?;
            Some(VmmStatePool::allocate_paged_merged(
                Arc::clone(&ctx),
                "paged_frames",
                layout,
                state_caps.total_pages,
            )?)
        };

        // 2. Allocate resident Weight and Carry buffers and stream bound weights using one
        //    shared pinned staging pool across the entire checkpoint.
        let mut staging_pool = WeightStagingPool::new(Arc::clone(&ctx))?;
        let mut weights = BTreeMap::new();
        let mut carry = BTreeMap::new();
        for (name, decl) in &graph.buffers {
            let max_bytes = decl.size_bytes.max_bound(&graph.vars).map_err(|err| {
                CudaError::verify(
                    format!("buffers.{name}.size_bytes"),
                    "evaluatable upper bound",
                    err.clone(),
                    err,
                )
            })?;
            let size_usize = usize::try_from(max_bytes).map_err(|_| {
                CudaError::verify(
                    format!("buffers.{name}.size_bytes"),
                    "size fitting in usize",
                    max_bytes.to_string(),
                    "buffer byte size exceeds usize",
                )
            })?;

            match &decl.kind {
                BufferKind::Weight { bind } => {
                    let buffer = DeviceBuffer::alloc_zeroed(Arc::clone(&ctx), size_usize)?;
                    if let Some(wb) = bind {
                        load_weight_bind_to_device_with_staging(
                            &ctx,
                            &transfer_stream,
                            &mut staging_pool,
                            name,
                            wb,
                            decl.dtype,
                            &buffer,
                            tensors,
                            &effective_ranks,
                        )?;
                    }
                    weights.insert(
                        name.clone(),
                        ResidentWeight {
                            buffer,
                            dtype: decl.dtype,
                            size_bytes: max_bytes,
                            bind: bind.clone(),
                            export: decl.export,
                        },
                    );
                }
                BufferKind::Carry => {
                    let buffer = DeviceBuffer::alloc_zeroed(Arc::clone(&ctx), size_usize)?;
                    carry.insert(name.clone(), (buffer, decl.dtype, max_bytes, decl.export));
                }
                _ => {}
            }
        }

        let derive_once_digest = compute_derive_once_digest(graph)?;
        let has_derive_programs = graph
            .programs
            .values()
            .any(|p| matches!(p.kind, ProgramKind::Derive));
        let has_weight_dependent_once = graph_has_weight_dependent_once(graph);

        Ok(Self {
            transfer: Mutex::new(TransferLane {
                pre_copy_event,
                post_copy_event,
                stream: transfer_stream,
            }),
            cache_session_active: AtomicBool::new(false),
            weights,
            paged_pool,
            paged_plane_names,
            states,
            state_decls,
            topology: graph.topology.clone(),
            carry,
            derive_once_digest,
            has_derive_programs,
            has_weight_dependent_once,
            ctx,
        })
    }

    /// Context owning these resident allocations.
    pub fn context(&self) -> &Arc<CudaContext> {
        &self.ctx
    }

    /// Executes `f` with exclusive access to the dedicated non-blocking transfer stream.
    pub(crate) fn with_transfer_stream<F, Out>(&self, f: F) -> Result<Out, CudaError>
    where
        F: FnOnce(&CudaStream) -> Result<Out, CudaError>,
    {
        let lane = self
            .transfer
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        f(&lane.stream)
    }

    /// Synchronizes the dedicated transfer stream, waiting for all previously enqueued transfers.
    pub(crate) fn sync_transfer_stream(&self) -> Result<(), CudaError> {
        let lane = self
            .transfer
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        lane.stream.synchronize()
    }

    /// Whether the loaded graph declares any load-time `ProgramKind::Derive` programs.
    pub fn has_derive_programs(&self) -> bool {
        self.has_derive_programs
    }

    /// Whether the loaded graph declares any `ProgramKind::Once` program that reads a resident
    /// `Weight` buffer (requiring re-execution during in-place weight refresh).
    pub fn has_weight_dependent_once(&self) -> bool {
        self.has_weight_dependent_once
    }

    /// Declared SPMD topology groups captured when these resident resources were loaded.
    pub fn topology(&self) -> &TopologyDecl {
        &self.topology
    }

    /// Looks up a resident weight buffer by name.
    pub fn weight(&self, name: &str) -> Option<&ResidentWeight> {
        self.weights.get(name)
    }

    /// Returns a deterministic map of resident weight names to their permanent GPU virtual addresses.
    pub fn weight_device_ptrs(&self) -> BTreeMap<String, u64> {
        self.weights
            .iter()
            .map(|(name, w)| (name.clone(), w.buffer.device_ptr()))
            .collect()
    }

    /// Returns the unified Page-First merged VMM pool covering all declared `StateKind::Paged`
    /// planes, if the graph declares at least one paged state.
    pub fn paged_pool(&self) -> Option<&VmmStatePool> {
        self.paged_pool.as_ref()
    }

    /// Looks up a permanent fixed-address VMM state pool by name.
    ///
    /// For any `StateKind::Paged` state, returns the shared Page-First merged VMM pool.
    pub fn state(&self, name: &str) -> Option<&VmmStatePool> {
        if let Some(pool) = self.states.get(name) {
            return Some(pool);
        }
        if self.paged_plane_names.contains(name) {
            return self.paged_pool.as_ref();
        }
        None
    }

    /// Resolves the permanent fixed GPU virtual base address for state `name`
    /// (`paged_pool.base_ptr() + plane_byte_offset` for paged planes, or `pool.base_ptr()`
    /// for `PerSeq`/`Fixed` pools).
    pub fn state_base_ptr(&self, name: &str) -> Result<u64, CudaError> {
        if let Some(pool) = self.states.get(name) {
            return Ok(pool.base_ptr());
        }
        if self.paged_plane_names.contains(name)
            && let Some(ref paged) = self.paged_pool
        {
            return paged.plane_base_ptr(name);
        }
        Err(CudaError::verify(
            format!("states.{name}"),
            "present resident VMM state pool",
            "missing",
            "state pool missing from ResidentResources",
        ))
    }

    /// Returns a deterministic map of state names to their permanent VMM base addresses
    /// (including per-plane byte offsets within the merged paged VMM pool).
    pub fn state_device_ptrs(&self) -> BTreeMap<String, u64> {
        let mut ptrs = BTreeMap::new();
        for (name, s) in &self.states {
            ptrs.insert(name.clone(), s.base_ptr());
        }
        if let Some(ref paged) = self.paged_pool {
            for name in &self.paged_plane_names {
                if let Ok(ptr) = paged.plane_base_ptr(name) {
                    ptrs.insert(name.clone(), ptr);
                }
            }
        }
        ptrs
    }

    /// Looks up a persistent carry buffer by name.
    pub fn carry_buffer(&self, name: &str) -> Option<&DeviceBuffer> {
        self.carry.get(name).map(|(b, _, _, _)| b)
    }

    /// Verifies that `new_verified` is structurally compatible for zero-copy `swap_graph` reuse
    /// of resident weights, persistent carry buffers, permanent VMM state pools, and load-time
    /// `Derive`/`Once` initialization semantics.
    pub fn verify_swap_graph_compatible(
        &self,
        new_verified: &VerifiedStepGraph,
    ) -> Result<(), CudaError> {
        let graph = new_verified.graph();

        if graph.topology != self.topology {
            return Err(CudaError::verify(
                "swap_graph.topology",
                format!("{:?}", self.topology),
                format!("{:?}", graph.topology),
                "topology group layout changed; structural changes require rolling restart instead of swap_graph",
            ));
        }

        // Check every state declaration matches in full (kind, export, and shard).
        if graph.states.len() != self.state_decls.len() {
            return Err(CudaError::verify(
                "swap_graph.states",
                format!("{} states matching resident layout", self.state_decls.len()),
                format!("{} states", graph.states.len()),
                "state layout changed; structural changes require rolling restart instead of swap_graph",
            ));
        }
        for (name, new_decl) in &graph.states {
            match self.state_decls.get(name) {
                None => {
                    return Err(CudaError::verify(
                        format!("swap_graph.states.{name}"),
                        "existing resident state name",
                        name,
                        "new StepGraph declares a state absent from ResidentResources",
                    ));
                }
                Some(old_decl) if old_decl != new_decl => {
                    return Err(CudaError::verify(
                        format!("swap_graph.states.{name}"),
                        format!("{old_decl:?}"),
                        format!("{new_decl:?}"),
                        "state declaration (kind/export/shard) changed; swap_graph cannot remap VMM state pools",
                    ));
                }
                Some(_) => {}
            }
        }

        // Check load-time Derive / Once initialization semantics did not change (otherwise derived
        // weights or Once-initialized tables would silently hold stale layout/contents).
        let new_derive_once_digest = compute_derive_once_digest(graph)?;
        if new_derive_once_digest != self.derive_once_digest {
            return Err(CudaError::verify(
                "swap_graph.derive_once",
                "identical Derive/Once programs, ops, modules, and Source bindings",
                "modified load-time Derive/Once initialization",
                "load-time Derive or Once initialization changed; structural reload required instead of swap_graph",
            ));
        }

        // Check every Weight and Carry buffer declared in `new_verified` matches resident layout.
        for (name, decl) in &graph.buffers {
            let max_bytes = decl.size_bytes.max_bound(&graph.vars).map_err(|err| {
                CudaError::verify(
                    format!("swap_graph.buffers.{name}.size_bytes"),
                    "evaluatable upper bound",
                    err.clone(),
                    err,
                )
            })?;
            match &decl.kind {
                BufferKind::Weight { bind } => match self.weights.get(name) {
                    None => {
                        return Err(CudaError::verify(
                            format!("swap_graph.weights.{name}"),
                            "existing resident weight buffer",
                            name,
                            "new StepGraph introduces a weight buffer not present in ResidentResources",
                        ));
                    }
                    Some(existing) => {
                        if existing.dtype != decl.dtype
                            || existing.size_bytes != max_bytes
                            || &existing.bind != bind
                            || existing.export != decl.export
                        {
                            return Err(CudaError::verify(
                                format!("swap_graph.weights.{name}"),
                                format!(
                                    "dtype={:?}, size_bytes={}, export={}, bind={:?}",
                                    existing.dtype,
                                    existing.size_bytes,
                                    existing.export,
                                    existing.bind
                                ),
                                format!(
                                    "dtype={:?}, size_bytes={max_bytes}, export={}, bind={bind:?}",
                                    decl.dtype, decl.export
                                ),
                                "weight buffer layout, export flag, or binding changed; swap_graph requires identical resident weight layout",
                            ));
                        }
                    }
                },
                BufferKind::Carry => match self.carry.get(name) {
                    None => {
                        return Err(CudaError::verify(
                            format!("swap_graph.carry.{name}"),
                            "existing resident carry buffer",
                            name,
                            "new StepGraph introduces a carry buffer not present in ResidentResources",
                        ));
                    }
                    Some((_, old_dt, old_bytes, old_export)) => {
                        if *old_dt != decl.dtype
                            || *old_bytes != max_bytes
                            || *old_export != decl.export
                        {
                            return Err(CudaError::verify(
                                format!("swap_graph.carry.{name}"),
                                format!(
                                    "dtype={old_dt:?}, size_bytes={old_bytes}, export={old_export}"
                                ),
                                format!(
                                    "dtype={:?}, size_bytes={max_bytes}, export={}",
                                    decl.dtype, decl.export
                                ),
                                "carry buffer layout or export flag changed; swap_graph requires identical carry layout",
                            ));
                        }
                    }
                },
                _ => {}
            }
        }

        Ok(())
    }

    /// Overwrites bound resident weights in place from `tensors` (for example, `DeviceTensors`
    /// during RL policy updates) without changing any device virtual address or invalidating
    /// captured CUDA Graphs.
    ///
    /// Rejects graphs that declare `ProgramKind::Derive` programs (preventing silent stale
    /// derived weights); call [`crate::Engine::refresh_weights_in_place`] instead when derived
    /// weights are present.
    pub fn refresh_weights_in_place(
        &self,
        tensors: &dyn Tensors,
        ranks: &RankAssignment,
    ) -> Result<(), CudaError> {
        if self.has_derive_programs || self.has_weight_dependent_once {
            return Err(CudaError::caller_api(
                "ResidentResources::refresh_weights_in_place",
                "graph without Derive or weight-dependent Once programs (or use Engine::refresh_weights_in_place)",
                "graph declares Derive or weight-dependent Once initialization",
                "refreshing bound weights directly would leave derived or Once-initialized buffers stale; call Engine::refresh_weights_in_place",
            ));
        }
        self.refresh_bound_weights_internal(tensors, ranks)
    }

    pub(crate) fn refresh_bound_weights_internal(
        &self,
        tensors: &dyn Tensors,
        ranks: &RankAssignment,
    ) -> Result<(), CudaError> {
        let effective_ranks = ranks.for_topology(&self.topology)?;
        let mut staging_pool = WeightStagingPool::new(Arc::clone(&self.ctx))?;
        let lane = self
            .transfer
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        for (name, entry) in &self.weights {
            if let Some(ref wb) = entry.bind {
                load_weight_bind_to_device_with_staging(
                    &self.ctx,
                    &lane.stream,
                    &mut staging_pool,
                    name,
                    wb,
                    entry.dtype,
                    &entry.buffer,
                    tensors,
                    &effective_ranks,
                )?;
            }
        }
        Ok(())
    }

    /// Returns the external VMM `GpuConfig` and 1:1 `frame_size` for attaching this resident
    /// Page-First merged VMM pool directly to `VeriCache` as a non-owned `GpuVram` tier.
    pub(crate) fn external_paged_slab_config(&self) -> Option<(GpuConfig, usize)> {
        let paged = self.paged_pool.as_ref()?;
        match paged.layout() {
            VmmStateLayout::Paged {
                frame_size,
                total_pages,
                ..
            } => Some((
                GpuConfig::external_vmm(
                    self.ctx.device_ordinal() as u32,
                    paged.base_ptr() as usize,
                    *total_pages,
                ),
                *frame_size,
            )),
            _ => None,
        }
    }

    /// Executes `f` inside a scoped `VeriCache` session bound directly over this instance's
    /// permanent fixed-address VMM paged pool (`GpuSlabSource::ExternalVmm` when paged states
    /// exist, or `CpuOnlyRuntime` for unpaged per-sequence-only models).
    pub fn with_cache_session<F, Out>(
        &self,
        cfg: ResidentCacheConfig,
        f: F,
    ) -> Result<Out, CudaError>
    where
        F: FnOnce(&mut ResidentCacheSession<'_, '_, '_>) -> Result<Out, CudaError>,
    {
        if self
            .cache_session_active
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return Err(CudaError::caller_api(
                "ResidentResources::with_cache_session",
                "at most one active VeriCache session per ResidentResources",
                "concurrent or re-entrant with_cache_session call",
                "the permanent external VMM paged slab cannot be simultaneously borrowed by two VeriCache sessions",
            ));
        }
        let _session_guard = CacheSessionGuard(&self.cache_session_active);
        self.ctx.bind_current()?;
        if let Some((gpu_cfg, frame_size)) = self.external_paged_slab_config() {
            let max_leases = (gpu_cfg.hbm_frames as usize)
                .saturating_add(cfg.dram_frames as usize)
                .saturating_add(128)
                .saturating_add(if cfg.nvme_dir.is_some() { 64 } else { 0 });
            let mut storage_cfg = StorageConfig::new(0, frame_size, cfg.dram_frames.max(1))
                .with_version_quota(cfg.version_quota)
                .with_max_leases(max_leases)
                .with_gpu(gpu_cfg);
            if let Some(ref nvme_dir) = cfg.nvme_dir {
                storage_cfg = storage_cfg.with_nvme(NvmeConfig::new(nvme_dir, cfg.nvme_frames));
            }
            VeriCache::<NoTransport, _, _, _, CudaRuntime>::with_runtime_session(
                storage_cfg,
                Vec::new(),
                DefaultPolicy::default(),
                |cache| {
                    let mut session = ResidentCacheSession {
                        resident: self,
                        backend: SessionBackend::Gpu(cache),
                    };
                    Ok(f(&mut session))
                },
            )
            .map_err(cache_error)?
        } else {
            let mut max_unit: u64 = 4096;
            for pool in self.states.values() {
                max_unit = max_unit.max(pool.logical_bytes() as u64);
            }
            let frame_size = align_frame_size(max_unit).map_err(pool_error)?;
            let mut storage_cfg = StorageConfig::new(0, frame_size, cfg.dram_frames.max(1))
                .with_version_quota(cfg.version_quota);
            if let Some(ref nvme_dir) = cfg.nvme_dir {
                storage_cfg = storage_cfg.with_nvme(NvmeConfig::new(nvme_dir, cfg.nvme_frames));
            }
            VeriCache::<NoTransport, _, _, _, CpuOnlyRuntime>::with_runtime_session(
                storage_cfg,
                Vec::new(),
                DefaultPolicy::default(),
                |cache| {
                    let mut session = ResidentCacheSession {
                        resident: self,
                        backend: SessionBackend::Cpu(cache),
                    };
                    Ok(f(&mut session))
                },
            )
            .map_err(cache_error)?
        }
    }

    /// Executes a pure-CPU [`CopyPlan`] on the dedicated transfer stream across all matching
    /// resident VMM state pools and synchronizes the transfer stream (including on partial error).
    pub fn apply_copy_plan(&self, plan: &CopyPlan) -> Result<(), CudaError> {
        if plan.is_empty() {
            return Ok(());
        }
        let lane = self
            .transfer
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let mut res = Ok(());
        for fence in &plan.wait_events {
            let raw_ev = fence.raw_handle();
            if raw_ev != 0
                && let Err(err) = lane.stream.wait_raw_event(raw_ev)
            {
                res = Err(err);
                break;
            }
        }
        if res.is_ok()
            && let Some(ref paged) = self.paged_pool
        {
            res = paged.enqueue_copy_plan(plan, &lane.stream);
        }
        if res.is_ok() {
            for pool in self.states.values() {
                if let Err(err) = pool.enqueue_copy_plan(plan, &lane.stream) {
                    res = Err(err);
                    break;
                }
            }
        }
        let sync_res = lane.stream.synchronize();
        res?;
        sync_res
    }

    /// Executes a pure-CPU [`CopyPlan`] asynchronously on the dedicated transfer stream using a
    /// non-blocking bidirectional CUDA event fence against `compute_stream` (zero host stream sync):
    ///
    /// 1. `compute_stream` records `pre_copy_event` and `transfer_stream` waits on it plus any
    ///    `plan.wait_events` from `Sealing` source pages;
    /// 2. `transfer_stream` executes all D2D `page_copies`, `slot_copy`, and `zero_slots`;
    /// 3. `transfer_stream` records `post_copy_event` and `compute_stream` waits on it before
    ///    issuing subsequent compute steps touching the destination pages/slot.
    pub(crate) fn apply_copy_plan_async(
        &self,
        plan: &CopyPlan,
        compute_stream: &CudaStream,
    ) -> Result<(), CudaError> {
        if plan.is_empty() {
            return Ok(());
        }
        let lane = self
            .transfer
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        lane.pre_copy_event.record(compute_stream)?;
        lane.stream.wait_event(&lane.pre_copy_event)?;
        let res = (|| -> Result<(), CudaError> {
            for fence in &plan.wait_events {
                let raw_ev = fence.raw_handle();
                if raw_ev != 0 {
                    lane.stream.wait_raw_event(raw_ev)?;
                }
            }
            if let Some(ref paged) = self.paged_pool {
                paged.enqueue_copy_plan(plan, &lane.stream)?;
            }
            for pool in self.states.values() {
                pool.enqueue_copy_plan(plan, &lane.stream)?;
            }
            lane.post_copy_event.record(&lane.stream)?;
            compute_stream.wait_event(&lane.post_copy_event)?;
            Ok(())
        })();
        if res.is_err() {
            let _ = lane.stream.synchronize();
        }
        res
    }
}

/// Computes a deterministic SHA-256 digest over all load-time `Derive`/`Once` programs, their
/// referenced ops, module content identities (`(sha256, kind, target_sm)` — independent of
/// filesystem path), and all referenced `Source` / `Workspace` / `Carry` / `Weight` declarations.
fn compute_derive_once_digest(graph: &StepGraph) -> Result<[u8; 32], CudaError> {
    let mut source_buffers = BTreeMap::new();
    for (name, decl) in &graph.buffers {
        if matches!(decl.kind, BufferKind::Source { .. }) {
            source_buffers.insert(name, decl);
        }
    }

    let mut init_programs = BTreeMap::new();
    let mut used_op_names = BTreeSet::new();
    let mut used_buf_names = BTreeSet::new();
    for (name, prog) in &graph.programs {
        if matches!(prog.kind, ProgramKind::Derive | ProgramKind::Once) {
            init_programs.insert(name, prog);
            for call in &prog.calls {
                used_op_names.insert(call.op.as_str());
                for arg in call.args.values() {
                    if let CallArg::Buffer { name: bname, .. } = arg {
                        used_buf_names.insert(bname.as_str());
                    }
                }
            }
        }
    }

    let mut used_buffers = BTreeMap::new();
    for bname in used_buf_names {
        if let Some(bdecl) = graph.buffers.get(bname) {
            used_buffers.insert(bname, bdecl);
        }
    }

    let mut used_ops = BTreeMap::new();
    let mut used_mod_names = BTreeSet::new();
    for op_name in used_op_names {
        if let Some(op_decl) = graph.ops.get(op_name) {
            used_ops.insert(op_name, op_decl);
            for launch in &op_decl.implementation.launches {
                if let LaunchTarget::Kernel { module, .. } = &launch.target {
                    used_mod_names.insert(module.as_str());
                }
            }
        }
    }

    // Hash module content identity `(sha256, kind, target_sm)` rather than filesystem `source`
    // path so moving artifacts to content-addressed `blobs/<sha256>` stays swap_graph-compatible.
    let mut used_module_identities = BTreeMap::new();
    for mod_name in used_mod_names {
        if let Some(mod_decl) = graph.modules.get(mod_name) {
            used_module_identities.insert(
                mod_name,
                (&mod_decl.sha256, mod_decl.kind, &mod_decl.target_sm),
            );
        }
    }

    let payload = serde_json::to_vec(&(
        &source_buffers,
        &used_buffers,
        &init_programs,
        &used_ops,
        &used_module_identities,
    ))
    .map_err(|err| {
        CudaError::verify(
            "swap_graph.derive_once",
            "serializable Derive/Once graph subset",
            err.to_string(),
            "failed to serialize load-time Derive/Once subset for compatibility digest",
        )
    })?;
    Ok(Sha256::digest(&payload).into())
}

/// Returns `true` if `graph` declares any `ProgramKind::Once` program that reads a resident
/// `BufferKind::Weight` buffer.
pub(crate) fn program_reads_weight(graph: &StepGraph, prog_name: &str) -> bool {
    let Some(prog) = graph.programs.get(prog_name) else {
        return false;
    };
    for call in &prog.calls {
        let Some(op_decl) = graph.ops.get(&call.op) else {
            continue;
        };
        for param in &op_decl.params {
            if !param.access.is_read() {
                continue;
            }
            if let Some(CallArg::Buffer { name, .. }) = call.args.get(&param.name)
                && matches!(
                    graph.buffers.get(name).map(|b| &b.kind),
                    Some(BufferKind::Weight { .. })
                )
            {
                return true;
            }
        }
    }
    false
}

fn graph_has_weight_dependent_once(graph: &StepGraph) -> bool {
    graph.programs.iter().any(|(name, prog)| {
        matches!(prog.kind, ProgramKind::Once) && program_reads_weight(graph, name)
    })
}
