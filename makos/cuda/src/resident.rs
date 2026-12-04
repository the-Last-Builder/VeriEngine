//! Long-lived resident GPU assets (`ResidentResources`): bound/derived weights,
//! permanent fixed-address CUDA VMM state pools, persistent carry buffers, and
//! 1-hop `VeriCache` H2D/D2H pipelined transfers.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::c_void;
use std::sync::{Arc, Mutex};

use makos_pool::{
    CopyPlan, chunk_count, fetch_gpu_pipelined, probe_local, publish_host_write_batch,
};
use makos_step::{
    BufferKind, CallArg, DType, LaunchTarget, ProgramKind, StateDecl, StepGraph, TopologyDecl,
    VerifiedStepGraph, WeightBind,
};
use sha2::{Digest, Sha256};
use vericache::transport::ByteTransport;
use vericache::{
    BatchReadSource, CacheError, DeviceRuntime, EvictionPolicy, HitLocation, ObjectKey,
    PeerRoutingPolicy, ReadHit, TieringPolicy, VeriCache,
};

use crate::error::CudaError;
use crate::memory::{CudaEvent, CudaStream, DeviceBuffer, RegisteredHostSlab, VmmStatePool};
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

/// Resident GPU weight buffer together with its static declaration for `load_over` checks.
pub struct ResidentWeight {
    pub buffer: DeviceBuffer,
    pub dtype: DType,
    pub size_bytes: u64,
    pub bind: Option<WeightBind>,
    pub export: bool,
}

struct TransferLane {
    pipeline_events: [CudaEvent; 2],
    stream: CudaStream,
}

/// Long-lived resident GPU assets preserved untouched across `load_over` profile hot swaps.
///
/// `ResidentResources` is `Send + Sync` (synchronizing transfer-stream operations internally)
/// so callers holding an `Arc<ResidentResources>` can overlap `VeriCache` hydration / `CopyPlan`
/// transfers on the dedicated transfer stream with concurrent compute submission on `Engine`.
pub struct ResidentResources {
    // Drop order matters: drain and destroy `transfer` streams/events BEFORE freeing weights,
    // carry buffers, or unmapping fixed-address VMM state pools, and release `ctx` last.
    transfer: Mutex<TransferLane>,
    weights: BTreeMap<String, ResidentWeight>,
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
    pub fn allocate_and_load_bound_weights(
        ctx: Arc<CudaContext>,
        verified: &VerifiedStepGraph,
        state_caps: &StatePoolCapacity,
        tensors: &dyn Tensors,
        ranks: &RankAssignment,
    ) -> Result<Self, CudaError> {
        let graph = verified.graph();
        let effective_ranks = ranks.for_topology(&graph.topology)?;
        let transfer_stream = CudaStream::new(Arc::clone(&ctx))?;
        let pipeline_events = [
            CudaEvent::new(Arc::clone(&ctx))?,
            CudaEvent::new(Arc::clone(&ctx))?,
        ];

        // 1. Allocate permanent fixed-address CUDA VMM state pools (never remapped at runtime).
        let mut states = BTreeMap::new();
        let mut state_decls = BTreeMap::new();
        for (name, decl) in &graph.states {
            let pool = VmmStatePool::allocate(
                Arc::clone(&ctx),
                name.clone(),
                decl.kind.clone(),
                state_caps.total_pages,
                state_caps.total_slots,
            )?;
            states.insert(name.clone(), pool);
            state_decls.insert(name.clone(), decl.clone());
        }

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
                pipeline_events,
                stream: transfer_stream,
            }),
            weights,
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
    ///
    /// Always synchronizes the transfer stream before returning if `f` leaves async work pending?
    /// No: callers control explicit stream synchronization (for example, batching multiple
    /// `zero_page_async` calls followed by a single `stream.synchronize()`).
    pub fn with_transfer_stream<F, Out>(&self, f: F) -> Result<Out, CudaError>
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
    pub fn sync_transfer_stream(&self) -> Result<(), CudaError> {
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

    /// Looks up a permanent fixed-address VMM state pool by name.
    pub fn state(&self, name: &str) -> Option<&VmmStatePool> {
        self.states.get(name)
    }

    /// Returns a deterministic map of state names to their permanent VMM base addresses.
    pub fn state_device_ptrs(&self) -> BTreeMap<String, u64> {
        self.states
            .iter()
            .map(|(name, s)| (name.clone(), s.base_ptr()))
            .collect()
    }

    /// Looks up a persistent carry buffer by name.
    pub fn carry_buffer(&self, name: &str) -> Option<&DeviceBuffer> {
        self.carry.get(name).map(|(b, _, _, _)| b)
    }

    /// Verifies that `new_verified` is structurally compatible for zero-copy `load_over` reuse
    /// of resident weights, persistent carry buffers, permanent VMM state pools, and load-time
    /// `Derive`/`Once` initialization semantics.
    pub fn verify_load_over_compatible(
        &self,
        new_verified: &VerifiedStepGraph,
    ) -> Result<(), CudaError> {
        let graph = new_verified.graph();

        if graph.topology != self.topology {
            return Err(CudaError::verify(
                "load_over.topology",
                format!("{:?}", self.topology),
                format!("{:?}", graph.topology),
                "topology group layout changed; structural changes require rolling restart instead of load_over",
            ));
        }

        // Check every state declaration matches in full (kind, export, and shard).
        if graph.states.len() != self.state_decls.len() {
            return Err(CudaError::verify(
                "load_over.states",
                format!("{} states matching resident layout", self.state_decls.len()),
                format!("{} states", graph.states.len()),
                "state layout changed; structural changes require rolling restart instead of load_over",
            ));
        }
        for (name, new_decl) in &graph.states {
            match self.state_decls.get(name) {
                None => {
                    return Err(CudaError::verify(
                        format!("load_over.states.{name}"),
                        "existing resident state name",
                        name,
                        "new StepGraph declares a state absent from ResidentResources",
                    ));
                }
                Some(old_decl) if old_decl != new_decl => {
                    return Err(CudaError::verify(
                        format!("load_over.states.{name}"),
                        format!("{old_decl:?}"),
                        format!("{new_decl:?}"),
                        "state declaration (kind/export/shard) changed; load_over cannot remap VMM state pools",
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
                "load_over.derive_once",
                "identical Derive/Once programs, ops, modules, and Source bindings",
                "modified load-time Derive/Once initialization",
                "load-time Derive or Once initialization changed; structural reload required instead of load_over",
            ));
        }

        // Check every Weight and Carry buffer declared in `new_verified` matches resident layout.
        for (name, decl) in &graph.buffers {
            let max_bytes = decl.size_bytes.max_bound(&graph.vars).map_err(|err| {
                CudaError::verify(
                    format!("load_over.buffers.{name}.size_bytes"),
                    "evaluatable upper bound",
                    err.clone(),
                    err,
                )
            })?;
            match &decl.kind {
                BufferKind::Weight { bind } => match self.weights.get(name) {
                    None => {
                        return Err(CudaError::verify(
                            format!("load_over.weights.{name}"),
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
                                format!("load_over.weights.{name}"),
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
                                "weight buffer layout, export flag, or binding changed; load_over requires identical resident weight layout",
                            ));
                        }
                    }
                },
                BufferKind::Carry => match self.carry.get(name) {
                    None => {
                        return Err(CudaError::verify(
                            format!("load_over.carry.{name}"),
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
                                format!("load_over.carry.{name}"),
                                format!(
                                    "dtype={old_dt:?}, size_bytes={old_bytes}, export={old_export}"
                                ),
                                format!(
                                    "dtype={:?}, size_bytes={max_bytes}, export={}",
                                    decl.dtype, decl.export
                                ),
                                "carry buffer layout or export flag changed; load_over requires identical carry layout",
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
        for pool in self.states.values() {
            if let Err(err) = pool.enqueue_copy_plan(plan, &lane.stream) {
                res = Err(err);
                break;
            }
        }
        let sync_res = lane.stream.synchronize();
        res?;
        sync_res
    }

    /// Scoped, unwind-safe CUDA page-locked host pinning over `cache`'s contiguous Host DRAM slab
    /// via runtime-`dlopen` `cuMemHostRegister_v2`, enabling true 1-hop asynchronous Copy Engine
    /// DMA with zero build-time CUDA linkage in `vericache`.
    ///
    /// Guarantees that before returning (on `Ok`, `Err`, or panic unwind):
    /// 1. All pending transfer-stream DMA completes (`cuStreamSynchronize`);
    /// 2. The Host DRAM slab is unregistered (`cuMemHostUnregister`) strictly before `cache` or
    ///    its owning `NodeStorage` can be dropped;
    /// 3. `cache.set_external_host_pinned(false)` is always restored.
    pub fn with_pinned_vericache_host_slab<T, E, P, R, RT, F, Out>(
        &self,
        cache: &mut VeriCache<'_, T, E, P, R, RT>,
        f: F,
    ) -> Result<Out, CudaError>
    where
        T: ByteTransport,
        E: EvictionPolicy,
        P: TieringPolicy,
        R: PeerRoutingPolicy,
        RT: DeviceRuntime,
        F: FnOnce(&mut VeriCache<'_, T, E, P, R, RT>) -> Result<Out, CudaError>,
    {
        if cache.is_host_pinned() {
            return Err(CudaError::caller_api(
                "with_pinned_vericache_host_slab",
                "unpinned VeriCache Host DRAM slab",
                "already pinned",
                "VeriCache Host DRAM slab is already pinned for device DMA",
            ));
        }
        let region = cache.host_slab_region();
        // SAFETY: `VeriCache::host_slab_region()` returns the live, page-aligned Host DRAM slab
        // backing `cache`. `ScopedVeriCachePin` borrows `cache` mutably for the entire lifetime of
        // `slab` and always synchronizes `transfer.stream` + drops `slab` (`cuMemHostUnregister`)
        // before returning or unwinding, guaranteeing unpin strictly precedes `NodeStorage` drop.
        let slab = unsafe {
            RegisteredHostSlab::register(Arc::clone(&self.ctx), region.base_addr, region.byte_len)?
        };
        cache.set_external_host_pinned(true);

        let guard = ScopedVeriCachePin {
            resident: self,
            cache,
            slab: Some(slab),
        };
        let out_res = f(guard.cache);
        let unpin_res = guard.finish();
        let out = out_res?;
        unpin_res?;
        Ok(out)
    }

    /// Publishes physical pages from `state_name` directly into `VeriCache` Host DRAM frames via
    /// [`publish_host_write_batch`] (`VeriCache::with_host_write_batch`) using async D2H DMA on
    /// `self.transfer_stream` with zero secondary host bounce.
    ///
    /// Supports both 1-frame-per-page and multi-frame chunked pages (`keys.len() == page_ids.len() * chunks_per_page`).
    pub fn publish_pages_to_vericache<T, E, P, R, RT>(
        &self,
        cache: &mut VeriCache<'_, T, E, P, R, RT>,
        state_name: &str,
        page_ids: &[u32],
        keys: &[ObjectKey],
    ) -> Result<usize, CudaError>
    where
        T: ByteTransport,
        E: EvictionPolicy,
        P: TieringPolicy,
        R: PeerRoutingPolicy,
        RT: DeviceRuntime,
    {
        let pool = self.states.get(state_name).ok_or_else(|| {
            CudaError::caller_api(
                format!("publish_pages_to_vericache({state_name})"),
                "declared resident state name",
                state_name,
                "state not found in ResidentResources",
            )
        })?;
        if page_ids.is_empty() {
            return Ok(0);
        }
        let (_, page_bytes) = pool.page_span(page_ids[0])?;
        let frame_size = cache.frame_size();
        let chunks_per_page = chunk_count(page_bytes as u64, frame_size)?;
        let expected_keys = page_ids.len().saturating_mul(chunks_per_page);
        if keys.len() != expected_keys {
            return Err(CudaError::caller_api(
                format!("publish_pages_to_vericache({state_name}).keys"),
                format!(
                    "{expected_keys} keys ({} pages * {chunks_per_page} chunks)",
                    page_ids.len()
                ),
                keys.len().to_string(),
                "object key count does not match page_ids * chunks_per_page",
            ));
        }

        let mut spans: Vec<(u64, usize)> = Vec::with_capacity(expected_keys);
        for &pid in page_ids {
            let (base, total) = pool.page_span(pid)?;
            for c in 0..chunks_per_page {
                let off = c * frame_size;
                let len = (total - off).min(frame_size);
                spans.push((base + off as u64, len));
            }
        }
        self.publish_device_spans_to_vericache(cache, &spans, keys, frame_size)
    }

    /// Hydrates physical pages into `state_name` directly from `VeriCache` via
    /// [`fetch_gpu_pipelined`] (`VeriCache::with_gpu_read_batch_pipelined`), issuing 1-hop
    /// H2D (`cuMemcpyHtoDAsync_v2`) / D2D (`cuMemcpyDtoDAsync_v2`) DMA directly into the
    /// permanent fixed-address VMM state pool with double-buffered `CUevent` sync per slot.
    pub fn hydrate_pages_from_vericache<T, E, P, R, RT>(
        &self,
        cache: &mut VeriCache<'_, T, E, P, R, RT>,
        state_name: &str,
        dst_page_ids: &[u32],
        keys: &[ObjectKey],
    ) -> Result<Vec<Option<ReadHit>>, CudaError>
    where
        T: ByteTransport,
        E: EvictionPolicy,
        P: TieringPolicy,
        R: PeerRoutingPolicy,
        RT: DeviceRuntime,
    {
        let pool = self.states.get(state_name).ok_or_else(|| {
            CudaError::caller_api(
                format!("hydrate_pages_from_vericache({state_name})"),
                "declared resident state name",
                state_name,
                "state not found in ResidentResources",
            )
        })?;
        if dst_page_ids.is_empty() {
            return Ok(Vec::new());
        }
        let (_, page_bytes) = pool.page_span(dst_page_ids[0])?;
        let frame_size = cache.frame_size();
        let chunks_per_page = chunk_count(page_bytes as u64, frame_size)?;
        let expected_keys = dst_page_ids.len().saturating_mul(chunks_per_page);
        if keys.len() != expected_keys {
            return Err(CudaError::caller_api(
                format!("hydrate_pages_from_vericache({state_name}).keys"),
                format!("{expected_keys} keys"),
                keys.len().to_string(),
                "object key count does not match dst_page_ids * chunks_per_page",
            ));
        }

        let mut spans: Vec<(u64, usize)> = Vec::with_capacity(expected_keys);
        for &pid in dst_page_ids {
            let (base, total) = pool.page_span(pid)?;
            for c in 0..chunks_per_page {
                let off = c * frame_size;
                let len = (total - off).min(frame_size);
                spans.push((base + off as u64, len));
            }
        }
        self.hydrate_device_spans_from_vericache(cache, &spans, keys)
    }

    /// Publishes a `PerSeq` state slot (automatically split across `chunk_count` frames) into
    /// `VeriCache` via `with_host_write_batch`.
    pub fn publish_per_seq_slot_to_vericache<T, E, P, R, RT>(
        &self,
        cache: &mut VeriCache<'_, T, E, P, R, RT>,
        state_name: &str,
        slot_id: u32,
        keys: &[ObjectKey],
    ) -> Result<usize, CudaError>
    where
        T: ByteTransport,
        E: EvictionPolicy,
        P: TieringPolicy,
        R: PeerRoutingPolicy,
        RT: DeviceRuntime,
    {
        let pool = self.states.get(state_name).ok_or_else(|| {
            CudaError::caller_api(
                format!("publish_per_seq_slot_to_vericache({state_name})"),
                "declared resident state name",
                state_name,
                "state not found in ResidentResources",
            )
        })?;
        let (base, slot_bytes) = pool.slot_span(slot_id)?;
        let frame_size = cache.frame_size();
        let chunks = chunk_count(slot_bytes as u64, frame_size)?;
        if keys.len() != chunks {
            return Err(CudaError::caller_api(
                format!("publish_per_seq_slot_to_vericache({state_name}).keys"),
                format!("{chunks} chunk keys for {slot_bytes} bytes at frame_size={frame_size}"),
                keys.len().to_string(),
                "object key count does not match PerSeq slot chunk count",
            ));
        }
        let mut spans = Vec::with_capacity(chunks);
        for c in 0..chunks {
            let off = c * frame_size;
            let len = (slot_bytes - off).min(frame_size);
            spans.push((base + off as u64, len));
        }
        self.publish_device_spans_to_vericache(cache, &spans, keys, frame_size)
    }

    /// Hydrates a `PerSeq` state slot (potentially spanning multiple `VeriCache` frames) via
    /// `VeriCache::with_gpu_read_batch_pipelined` 1-hop H2D/D2D DMA directly into VMM memory.
    pub fn hydrate_per_seq_slot_from_vericache<T, E, P, R, RT>(
        &self,
        cache: &mut VeriCache<'_, T, E, P, R, RT>,
        state_name: &str,
        dst_slot_id: u32,
        keys: &[ObjectKey],
    ) -> Result<Vec<Option<ReadHit>>, CudaError>
    where
        T: ByteTransport,
        E: EvictionPolicy,
        P: TieringPolicy,
        R: PeerRoutingPolicy,
        RT: DeviceRuntime,
    {
        let pool = self.states.get(state_name).ok_or_else(|| {
            CudaError::caller_api(
                format!("hydrate_per_seq_slot_from_vericache({state_name})"),
                "declared resident state name",
                state_name,
                "state not found in ResidentResources",
            )
        })?;
        let (base, slot_bytes) = pool.slot_span(dst_slot_id)?;
        let frame_size = cache.frame_size();
        let chunks = chunk_count(slot_bytes as u64, frame_size)?;
        if keys.len() != chunks {
            return Err(CudaError::caller_api(
                format!("hydrate_per_seq_slot_from_vericache({state_name}).keys"),
                format!("{chunks} chunk keys for {slot_bytes} bytes at frame_size={frame_size}"),
                keys.len().to_string(),
                "object key count does not match PerSeq slot chunk count",
            ));
        }
        let mut spans = Vec::with_capacity(chunks);
        for c in 0..chunks {
            let off = c * frame_size;
            let len = (slot_bytes - off).min(frame_size);
            spans.push((base + off as u64, len));
        }
        self.hydrate_device_spans_from_vericache(cache, &spans, keys)
    }

    fn publish_device_spans_to_vericache<T, E, P, R, RT>(
        &self,
        cache: &mut VeriCache<'_, T, E, P, R, RT>,
        spans: &[(u64, usize)],
        keys: &[ObjectKey],
        frame_size: usize,
    ) -> Result<usize, CudaError>
    where
        T: ByteTransport,
        E: EvictionPolicy,
        P: TieringPolicy,
        R: PeerRoutingPolicy,
        RT: DeviceRuntime,
    {
        self.ctx.bind_current()?;
        let driver = self.ctx.driver();
        let lane = self
            .transfer
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let stream = &lane.stream;
        let pending_zero_tails: RefCell<Vec<(usize, usize)>> = RefCell::new(Vec::new());
        let cuda_err: RefCell<Option<CudaError>> = RefCell::new(None);

        let res = publish_host_write_batch(
            cache,
            keys,
            |key_idx, host_addr| {
                let (src_dev_ptr, copy_len) = spans[key_idx];
                // SAFETY: `host_addr` is a writable `frame_size`-byte VeriCache host frame
                // reserved until `on_flush` completes; `src_dev_ptr` is valid mapped VMM memory
                // of at least `copy_len <= frame_size` bytes on `self.ctx`.
                let rc = unsafe {
                    (driver.cuMemcpyDtoHAsync)(
                        host_addr as *mut c_void,
                        src_dev_ptr,
                        copy_len,
                        stream.raw(),
                    )
                };
                if let Err(err) = driver.check(rc, "cuMemcpyDtoHAsync(VeriCache::publish)") {
                    *cuda_err.borrow_mut() = Some(err);
                    return Err(CacheError::Init("CUDA D2H async copy failed".to_owned()));
                }
                if copy_len < frame_size {
                    pending_zero_tails
                        .borrow_mut()
                        .push((host_addr + copy_len, frame_size - copy_len));
                }
                Ok(())
            },
            || {
                if let Err(err) = stream.synchronize() {
                    if cuda_err.borrow().is_none() {
                        *cuda_err.borrow_mut() = Some(err);
                    }
                    return Err(CacheError::Init(
                        "CUDA transfer stream sync failed".to_owned(),
                    ));
                }
                // Deterministic zero-padding of frame alignment tails after D2H completes.
                for (tail_addr, tail_len) in pending_zero_tails.borrow_mut().drain(..) {
                    // SAFETY: `[tail_addr, tail_addr + tail_len)` is the unused trailing alignment
                    // padding inside a VeriCache reserved write frame still exclusively owned until
                    // `on_flush` returns.
                    unsafe {
                        std::ptr::write_bytes(tail_addr as *mut u8, 0, tail_len);
                    }
                }
                Ok(())
            },
        );

        if let Some(err) = cuda_err.into_inner() {
            return Err(err);
        }
        res.map_err(CudaError::from)
    }

    fn hydrate_device_spans_from_vericache<T, E, P, R, RT>(
        &self,
        cache: &mut VeriCache<'_, T, E, P, R, RT>,
        spans: &[(u64, usize)],
        keys: &[ObjectKey],
    ) -> Result<Vec<Option<ReadHit>>, CudaError>
    where
        T: ByteTransport,
        E: EvictionPolicy,
        P: TieringPolicy,
        R: PeerRoutingPolicy,
        RT: DeviceRuntime,
    {
        self.ctx.bind_current()?;
        let driver = self.ctx.driver();
        let lane = self
            .transfer
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let stream = &lane.stream;
        let slot_events = &lane.pipeline_events;
        let cuda_err: RefCell<Option<CudaError>> = RefCell::new(None);

        // Schedule hot local tiers (GPU HBM -> Host DRAM) ahead of colder tiers (NVMe/remote)
        // so promoting cold NVMe frames into Host DRAM never evicts hot DRAM frames belonging to
        // the same hydration batch before they are DMA'd (eliminating sequential-scan LRU thrash).
        let probed = probe_local(cache, keys);
        let mut order: Vec<usize> = (0..keys.len()).collect();
        order.sort_by_key(|&idx| match probed.get(idx).copied().flatten() {
            Some(HitLocation::LocalGpu) => 0u8,
            Some(HitLocation::LocalDram) => 1u8,
            Some(HitLocation::LocalNvme) => 2u8,
            _ => 3u8,
        });
        let ordered_keys: Vec<ObjectKey> = order.iter().map(|&i| keys[i]).collect();

        let res = fetch_gpu_pipelined(
            cache,
            &ordered_keys,
            |slot, entries| {
                for &(ord_idx, source) in entries {
                    let (dst_dev_ptr, copy_len) = spans[order[ord_idx]];
                    let rc = match source {
                        BatchReadSource::PinnedHost(host_addr) => {
                            // SAFETY: `host_addr` is a leased VeriCache Host DRAM frame guaranteed
                            // live and immutable until `on_chunk_sync(slot)` returns; `dst_dev_ptr`
                            // is valid mapped VMM state memory of at least `copy_len` bytes.
                            unsafe {
                                (driver.cuMemcpyHtoDAsync)(
                                    dst_dev_ptr,
                                    host_addr as *const c_void,
                                    copy_len,
                                    stream.raw(),
                                )
                            }
                        }
                        BatchReadSource::GpuDevice(src_dev_addr) => {
                            // SAFETY: `src_dev_addr` is a leased VeriCache GPU frame live until
                            // `on_chunk_sync(slot)` returns; `dst_dev_ptr` is valid VMM state memory.
                            unsafe {
                                (driver.cuMemcpyDtoDAsync)(
                                    dst_dev_ptr,
                                    src_dev_addr as u64,
                                    copy_len,
                                    stream.raw(),
                                )
                            }
                        }
                    };
                    if let Err(err) = driver.check(rc, "cuMemcpyAsync(VeriCache::hydrate)") {
                        // Drain any earlier async copies already queued on `stream` for this
                        // chunk BEFORE returning `Err`, because `VeriCache` immediately releases
                        // the current chunk's host leases without invoking `on_chunk_sync(slot)`.
                        let _ = stream.synchronize();
                        *cuda_err.borrow_mut() = Some(err);
                        return Err(CacheError::Init(
                            "CUDA 1-hop hydrate copy failed".to_owned(),
                        ));
                    }
                }
                if let Err(err) = slot_events[slot & 1].record(stream) {
                    let _ = stream.synchronize();
                    *cuda_err.borrow_mut() = Some(err);
                    return Err(CacheError::Init("CUDA event record failed".to_owned()));
                }
                Ok(())
            },
            |slot| {
                if let Err(err) = slot_events[slot & 1].synchronize() {
                    if cuda_err.borrow().is_none() {
                        *cuda_err.borrow_mut() = Some(err);
                    }
                    return Err(CacheError::Init("CUDA event sync failed".to_owned()));
                }
                Ok(())
            },
        );

        if let Some(err) = cuda_err.into_inner() {
            return Err(err);
        }
        let ordered_hits = res.map_err(CudaError::from)?;
        let mut restored = vec![None; keys.len()];
        for (ord_idx, hit) in ordered_hits.into_iter().enumerate() {
            if let Some(&orig_idx) = order.get(ord_idx) {
                restored[orig_idx] = hit;
            }
        }
        Ok(restored)
    }
}

struct ScopedVeriCachePin<'r, 'c, 'v, T, E, P, R, RT>
where
    T: ByteTransport,
    E: EvictionPolicy,
    P: TieringPolicy,
    R: PeerRoutingPolicy,
    RT: DeviceRuntime,
{
    resident: &'r ResidentResources,
    cache: &'c mut VeriCache<'v, T, E, P, R, RT>,
    slab: Option<RegisteredHostSlab>,
}

impl<T, E, P, R, RT> ScopedVeriCachePin<'_, '_, '_, T, E, P, R, RT>
where
    T: ByteTransport,
    E: EvictionPolicy,
    P: TieringPolicy,
    R: PeerRoutingPolicy,
    RT: DeviceRuntime,
{
    fn finish(mut self) -> Result<(), CudaError> {
        let sync_res = self.resident.sync_transfer_stream();
        // Drop `RegisteredHostSlab` (`cuMemHostUnregister`) strictly after draining transfer DMA.
        let _ = self.slab.take();
        self.cache.set_external_host_pinned(false);
        sync_res
    }
}

impl<T, E, P, R, RT> Drop for ScopedVeriCachePin<'_, '_, '_, T, E, P, R, RT>
where
    T: ByteTransport,
    E: EvictionPolicy,
    P: TieringPolicy,
    R: PeerRoutingPolicy,
    RT: DeviceRuntime,
{
    fn drop(&mut self) {
        if let Some(slab) = self.slab.take() {
            let _ = self.resident.sync_transfer_stream();
            drop(slab);
            self.cache.set_external_host_pinned(false);
        }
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
    // path so moving artifacts to content-addressed `blobs/<sha256>` stays load_over-compatible.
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
            "load_over.derive_once",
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
