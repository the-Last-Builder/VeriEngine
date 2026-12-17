//! Permanent fixed-address CUDA VMM state pools (`VmmStatePool`, `StatePools`) and
//! dedicated transfer-stream `CopyPlan` execution (zero `unsafe`, zero direct `vericache` ops).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use veriengine_pool::{
    CopyPlan, PagedFrameLayout, PagedPlaneLayout, PerSeqFrameLayout, PerSeqPlaneLayout, StateSpec,
};
use veriengine_step::{StateKind, VerifiedStepGraph, graph_ir};

use crate::error::CudaError;
use crate::sys::{CudaContext, CudaEvent, CudaStream, VmmRegion};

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

/// Layout metadata for one fixed-address persistent state pool allocated with CUDA VMM.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VmmStateLayout {
    /// Page-First merged frame pool storing all `StateKind::Paged` planes of a model in
    /// contiguous 4096 B-aligned frames with 128 B per-plane offsets.
    Paged {
        tokens_per_page: u32,
        frame_size: usize,
        total_pages: u32,
        planes: BTreeMap<String, PagedPlaneLayout>,
    },
    /// Merged per-sequence frame pool storing all `StateKind::PerSeq` planes of a model
    /// (slot 0 permanently reserved and zeroed).
    PerSeq {
        frame_size: usize,
        total_slots: u32,
        planes: BTreeMap<String, PerSeqPlaneLayout>,
    },
}

/// Logical address selector within a [`VmmStatePool`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StateSpan<'a> {
    /// Whole merged frame for `page_id` in a `Paged` pool.
    PagedFrame(u32),
    /// Single named plane within `page_id` in a `Paged` pool.
    PagedPlane { plane: &'a str, page: u32 },
    /// Whole merged frame for `slot_id` in a `PerSeq` pool.
    PerSeqSlot(u32),
    /// Single named plane within `slot_id` in a `PerSeq` pool.
    PerSeqPlane { plane: &'a str, slot: u32 },
}

/// Persistent GPU state pool backed by a permanent fixed-address CUDA VMM region.
///
/// The mapping is established once at load time and never remapped at runtime, preserving
/// CUDA Graph, TMA descriptor, and future cross-process Fabric / RDMA address stability.
pub struct VmmStatePool {
    name: String,
    kind: StateKind,
    layout: VmmStateLayout,
    region: VmmRegion,
}

impl VmmStatePool {
    pub(crate) fn allocate_paged_merged(
        ctx: Arc<CudaContext>,
        name: impl Into<String>,
        paged_layout: PagedFrameLayout,
        total_pages: u32,
    ) -> Result<Self, CudaError> {
        let name = name.into();
        if total_pages == 0 {
            return Err(CudaError::caller_api(
                format!("states.{name}.total_pages"),
                ">= 1",
                "0",
                "paged VMM state pool requires at least 1 page",
            ));
        }
        let logical_bytes = paged_layout
            .frame_size
            .checked_mul(total_pages as usize)
            .ok_or_else(|| {
                CudaError::caller_api(
                    format!("states.{name}"),
                    "total merged paged state bytes fitting in usize",
                    "overflow",
                    "merged paged state pool total byte size overflow",
                )
            })?;
        let total_bpt: u64 = paged_layout
            .planes
            .values()
            .fold(0u64, |acc, p| acc.saturating_add(p.bytes_per_token));
        let kind = StateKind::Paged {
            bytes_per_token: total_bpt.max(1),
            tokens_per_page: paged_layout.tokens_per_page,
        };
        let layout = VmmStateLayout::Paged {
            tokens_per_page: paged_layout.tokens_per_page,
            frame_size: paged_layout.frame_size,
            total_pages,
            planes: paged_layout.planes,
        };
        let region = VmmRegion::allocate_zeroed(ctx, &name, logical_bytes)?;
        Ok(Self {
            name,
            kind,
            layout,
            region,
        })
    }

    pub(crate) fn allocate_per_seq_merged(
        ctx: Arc<CudaContext>,
        name: impl Into<String>,
        per_seq_layout: PerSeqFrameLayout,
        total_slots: u32,
    ) -> Result<Self, CudaError> {
        let name = name.into();
        if total_slots < 2 {
            return Err(CudaError::caller_api(
                format!("states.{name}.total_slots"),
                ">= 2 (slot 0 permanently reserved)",
                total_slots.to_string(),
                "PerSeq VMM state pool requires total_slots >= 2",
            ));
        }
        let logical_bytes = per_seq_layout
            .frame_size
            .checked_mul(total_slots as usize)
            .ok_or_else(|| {
                CudaError::caller_api(
                    format!("states.{name}"),
                    "total merged per-seq state bytes fitting in usize",
                    "overflow",
                    "merged per-seq state pool total byte size overflow",
                )
            })?;
        let kind = StateKind::PerSeq {
            bytes_per_seq: per_seq_layout.frame_size as u64,
        };
        let layout = VmmStateLayout::PerSeq {
            frame_size: per_seq_layout.frame_size,
            total_slots,
            planes: per_seq_layout.planes,
        };
        let region = VmmRegion::allocate_zeroed(ctx, &name, logical_bytes)?;
        Ok(Self {
            name,
            kind,
            layout,
            region,
        })
    }

    /// Declared state or merged pool name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Declared state specification kind.
    pub fn kind(&self) -> &StateKind {
        &self.kind
    }

    /// Concrete VMM layout metadata.
    pub fn layout(&self) -> &VmmStateLayout {
        &self.layout
    }

    /// Permanent fixed GPU virtual base address (never changes for the lifetime of this pool).
    pub fn base_ptr(&self) -> u64 {
        self.region.base_ptr()
    }

    /// Reserved VMM byte size (rounded up to hardware granularity).
    pub fn reserved_bytes(&self) -> usize {
        self.region.reserved_bytes()
    }

    /// Logical state capacity in bytes.
    pub fn logical_bytes(&self) -> usize {
        self.region.logical_bytes()
    }

    /// Permanent fixed GPU base pointer for one named plane inside a merged `Paged` or `PerSeq` pool.
    pub fn plane_base_ptr(&self, plane_name: &str) -> Result<u64, CudaError> {
        match &self.layout {
            VmmStateLayout::Paged { planes, .. } => {
                let plane = planes.get(plane_name).ok_or_else(|| {
                    CudaError::caller_api(
                        format!("states.{plane_name}"),
                        "declared paged plane name",
                        plane_name,
                        "paged plane not found in merged VMM state pool",
                    )
                })?;
                Ok(self.region.base_ptr() + plane.byte_offset)
            }
            VmmStateLayout::PerSeq { planes, .. } => {
                let plane = planes.get(plane_name).ok_or_else(|| {
                    CudaError::caller_api(
                        format!("states.{plane_name}"),
                        "declared per-seq plane name",
                        plane_name,
                        "per-seq plane not found in merged VMM state pool",
                    )
                })?;
                Ok(self.region.base_ptr() + plane.byte_offset)
            }
        }
    }

    /// Resolves `(device_ptr, byte_len)` for `span`.
    pub fn span(&self, span: StateSpan<'_>) -> Result<(u64, usize), CudaError> {
        let (off, len) = self.span_offset_len(span)?;
        Ok((self.region.base_ptr() + off as u64, len))
    }

    pub(crate) fn span_offset_len(&self, span: StateSpan<'_>) -> Result<(usize, usize), CudaError> {
        match (span, &self.layout) {
            (
                StateSpan::PagedFrame(page_id),
                VmmStateLayout::Paged {
                    frame_size,
                    total_pages,
                    ..
                },
            ) => {
                if page_id >= *total_pages {
                    return Err(CudaError::caller_api(
                        format!("states.{}.page_id", self.name),
                        format!("0..{total_pages}"),
                        page_id.to_string(),
                        "page_id out of bounds for VMM state pool",
                    ));
                }
                Ok(((page_id as usize).saturating_mul(*frame_size), *frame_size))
            }
            (
                StateSpan::PagedPlane {
                    plane: plane_name,
                    page: page_id,
                },
                VmmStateLayout::Paged {
                    frame_size,
                    total_pages,
                    planes,
                    ..
                },
            ) => {
                if page_id >= *total_pages {
                    return Err(CudaError::caller_api(
                        format!("states.{plane_name}.page_id"),
                        format!("0..{total_pages}"),
                        page_id.to_string(),
                        "page_id out of bounds for VMM state pool",
                    ));
                }
                let plane = planes.get(plane_name).ok_or_else(|| {
                    CudaError::caller_api(
                        format!("states.{plane_name}"),
                        "declared paged plane name",
                        plane_name,
                        "paged plane not found in merged VMM state pool",
                    )
                })?;
                let len = usize::try_from(plane.logical_bytes).map_err(|_| {
                    CudaError::caller_api(
                        format!("states.{plane_name}"),
                        "logical_bytes fitting in usize",
                        plane.logical_bytes.to_string(),
                        "plane logical byte size exceeds usize",
                    )
                })?;
                let plane_off = usize::try_from(plane.byte_offset).map_err(|_| {
                    CudaError::caller_api(
                        format!("states.{plane_name}"),
                        "byte_offset fitting in usize",
                        plane.byte_offset.to_string(),
                        "plane byte offset exceeds usize",
                    )
                })?;
                let off = (page_id as usize)
                    .saturating_mul(*frame_size)
                    .saturating_add(plane_off);
                Ok((off, len))
            }
            (
                StateSpan::PerSeqSlot(slot_id),
                VmmStateLayout::PerSeq {
                    frame_size,
                    total_slots,
                    ..
                },
            ) => {
                if slot_id >= *total_slots {
                    return Err(CudaError::caller_api(
                        format!("states.{}.slot_id", self.name),
                        format!("0..{total_slots}"),
                        slot_id.to_string(),
                        "slot_id out of bounds for VMM state pool",
                    ));
                }
                Ok(((slot_id as usize).saturating_mul(*frame_size), *frame_size))
            }
            (
                StateSpan::PerSeqPlane {
                    plane: plane_name,
                    slot: slot_id,
                },
                VmmStateLayout::PerSeq {
                    frame_size,
                    total_slots,
                    planes,
                },
            ) => {
                if slot_id >= *total_slots {
                    return Err(CudaError::caller_api(
                        format!("states.{plane_name}.slot_id"),
                        format!("0..{total_slots}"),
                        slot_id.to_string(),
                        "slot_id out of bounds for VMM state pool",
                    ));
                }
                let plane = planes.get(plane_name).ok_or_else(|| {
                    CudaError::caller_api(
                        format!("states.{plane_name}"),
                        "declared per-seq plane name",
                        plane_name,
                        "per-seq plane not found in merged VMM state pool",
                    )
                })?;
                let len = usize::try_from(plane.logical_bytes).map_err(|_| {
                    CudaError::caller_api(
                        format!("states.{plane_name}"),
                        "logical_bytes fitting in usize",
                        plane.logical_bytes.to_string(),
                        "plane logical byte size exceeds usize",
                    )
                })?;
                let plane_off = usize::try_from(plane.byte_offset).map_err(|_| {
                    CudaError::caller_api(
                        format!("states.{plane_name}"),
                        "byte_offset fitting in usize",
                        plane.byte_offset.to_string(),
                        "plane byte offset exceeds usize",
                    )
                })?;
                let off = (slot_id as usize)
                    .saturating_mul(*frame_size)
                    .saturating_add(plane_off);
                Ok((off, len))
            }
            (req, _) => Err(CudaError::caller_api(
                format!("states.{}", self.name),
                format!("layout matching {req:?}"),
                format!("{:?}", self.kind),
                "requested StateSpan does not match VMM state pool kind",
            )),
        }
    }

    pub(crate) fn read_span_to_host(&self, span: StateSpan<'_>) -> Result<Vec<u8>, CudaError> {
        let (off, len) = self.span_offset_len(span)?;
        let mut out = vec![0u8; len];
        self.region
            .read_to_host(off, &mut out, "VmmStatePool::read_span")?;
        Ok(out)
    }

    pub(crate) fn write_span_slice_from_host(
        &self,
        span: StateSpan<'_>,
        byte_offset: usize,
        src: &[u8],
    ) -> Result<(), CudaError> {
        let (off, span_len) = self.span_offset_len(span)?;
        let end = byte_offset.checked_add(src.len()).ok_or_else(|| {
            CudaError::caller_api(
                "VmmStatePool::write_span_slice",
                "in-bounds offset",
                "overflow",
                "offset overflow",
            )
        })?;
        if end > span_len {
            return Err(CudaError::caller_api(
                "VmmStatePool::write_span_slice",
                format!("<= {span_len} bytes"),
                format!("{byte_offset} + {} bytes", src.len()),
                "host-to-device state slice exceeds VMM span capacity",
            ));
        }
        self.region
            .write_from_host(off + byte_offset, src, "VmmStatePool::write_span_slice")
    }

    pub(crate) fn zero_page_async(
        &self,
        page_id: u32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let (off, len) = self.span_offset_len(StateSpan::PagedFrame(page_id))?;
        self.region
            .zero_range_async(off, len, stream, "cuMemsetD8Async(page)")
    }

    pub(crate) fn zero_slot_async(
        &self,
        slot_id: u32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let (off, len) = self.span_offset_len(StateSpan::PerSeqSlot(slot_id))?;
        self.region
            .zero_range_async(off, len, stream, "cuMemsetD8Async(slot)")
    }

    pub(crate) fn enqueue_copy_plan(
        &self,
        plan: &CopyPlan,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        match self.layout {
            VmmStateLayout::Paged { .. } => {
                for &(src_page, dst_page) in &plan.page_copies {
                    let (src_off, len) = self.span_offset_len(StateSpan::PagedFrame(src_page))?;
                    let (dst_off, _) = self.span_offset_len(StateSpan::PagedFrame(dst_page))?;
                    self.region.copy_internal_async(
                        dst_off,
                        src_off,
                        len,
                        stream,
                        "cuMemcpyDtoDAsync(CopyPlan::page_copy)",
                    )?;
                }
            }
            VmmStateLayout::PerSeq { .. } => {
                if let Some((src_slot, dst_slot)) = plan.slot_copy {
                    let (src_off, len) = self.span_offset_len(StateSpan::PerSeqSlot(src_slot))?;
                    let (dst_off, _) = self.span_offset_len(StateSpan::PerSeqSlot(dst_slot))?;
                    self.region.copy_internal_async(
                        dst_off,
                        src_off,
                        len,
                        stream,
                        "cuMemcpyDtoDAsync(CopyPlan::slot_copy)",
                    )?;
                }
                for &slot_id in &plan.zero_slots {
                    self.zero_slot_async(slot_id, stream)?;
                }
            }
        }
        Ok(())
    }
}

struct TransferLane {
    pre_copy_event: CudaEvent,
    post_copy_event: CudaEvent,
    stream: CudaStream,
}

/// Opaque borrowed reference to an `Engine`'s primary compute stream (`lane 0`) bound
/// to a specific [`StatePools`] instance, keeping raw `CUstream` handles strictly private.
#[derive(Clone, Copy)]
pub struct ComputeStreamRef<'a> {
    pub(crate) state_pools: &'a StatePools,
    pub(crate) stream: &'a CudaStream,
}

/// Shared permanent fixed-address CUDA VMM state pools (merged `Paged` and merged `PerSeq`)
/// together with a dedicated transfer stream for [`CopyPlan`] execution.
///
/// Shared via `Arc<StatePools>` between `Engine` (compute execution) and
/// `CacheSession` (multi-tier `VeriCache` management) so transfers and compute can
/// overlap cleanly without circular ownership.
pub struct StatePools {
    // Field drop order is critical: drain and destroy `transfer` streams/events BEFORE unmapping
    // fixed-address VMM state pools, and release `ctx` last.
    transfer: Mutex<TransferLane>,
    cache_session_active: AtomicBool,
    paged_pool: Option<VmmStatePool>,
    paged_plane_names: BTreeSet<String>,
    per_seq_pool: Option<VmmStatePool>,
    per_seq_plane_names: BTreeSet<String>,
    ctx: Arc<CudaContext>,
}

impl Drop for StatePools {
    fn drop(&mut self) {
        if let Ok(lane) = self.transfer.lock() {
            let _ = lane.stream.synchronize();
        }
    }
}

impl StatePools {
    /// Allocates permanent fixed-address CUDA VMM state pools matching every state declared in
    /// `verified` with capacities given by `caps`.
    pub fn allocate(
        ctx: Arc<CudaContext>,
        verified: &VerifiedStepGraph,
        caps: &StatePoolCapacity,
    ) -> Result<Arc<Self>, CudaError> {
        let (mut pools, paged) = Self::allocate_fixed(ctx, verified, caps.total_slots)?;
        if let Some(layout) = paged {
            pools.allocate_paged(layout, caps.total_pages)?;
        }
        Ok(Arc::new(pools))
    }

    pub(crate) fn allocate_paged(
        &mut self,
        layout: PagedFrameLayout,
        pages: u32,
    ) -> Result<(), CudaError> {
        self.paged_pool = Some(VmmStatePool::allocate_paged_merged(
            Arc::clone(&self.ctx),
            "paged_frames",
            layout,
            pages,
        )?);
        Ok(())
    }

    /// Build the transfer lane and fixed PerSeq storage first, without binding Paged addresses.
    pub(crate) fn allocate_fixed(
        ctx: Arc<CudaContext>,
        verified: &VerifiedStepGraph,
        total_slots: u32,
    ) -> Result<(Self, Option<PagedFrameLayout>), CudaError> {
        let graph = graph_ir(verified.graph());
        let transfer_stream = CudaStream::new(Arc::clone(&ctx))?;
        let pre_copy_event = CudaEvent::new(Arc::clone(&ctx))?;
        let post_copy_event = CudaEvent::new(Arc::clone(&ctx))?;

        let mut paged_specs = Vec::new();
        let mut paged_plane_names = BTreeSet::new();
        let mut per_seq_specs = Vec::new();
        let mut per_seq_plane_names = BTreeSet::new();

        for decl in &graph.states {
            match decl.kind {
                StateKind::Paged {
                    bytes_per_token,
                    tokens_per_page,
                } => {
                    paged_plane_names.insert(decl.name.clone());
                    paged_specs.push(StateSpec::Paged {
                        name: decl.name.clone(),
                        bytes_per_token,
                        tokens_per_page,
                    });
                }
                StateKind::PerSeq { bytes_per_seq } => {
                    per_seq_plane_names.insert(decl.name.clone());
                    per_seq_specs.push(StateSpec::PerSeq {
                        name: decl.name.clone(),
                        bytes_per_seq,
                    });
                }
            }
        }

        let paged = if paged_specs.is_empty() {
            None
        } else {
            PagedFrameLayout::from_specs(&paged_specs).map_err(|err| {
                CudaError::verify(
                    "states.paged",
                    "valid merged Page-First state layout",
                    err.to_string(),
                    "failed to compute merged Page-First layout for Paged states",
                )
            })?
        };

        let per_seq_pool = if per_seq_specs.is_empty() {
            None
        } else {
            let layout = PerSeqFrameLayout::from_specs(&per_seq_specs)
                .map_err(|err| {
                    CudaError::verify(
                        "states.per_seq",
                        "valid merged PerSeq state layout",
                        err.to_string(),
                        "failed to compute merged layout for PerSeq states",
                    )
                })?
                .ok_or_else(|| {
                    CudaError::verify(
                        "states.per_seq",
                        "non-empty PerSeqFrameLayout",
                        "None",
                        "missing PerSeqFrameLayout for non-empty PerSeq state set",
                    )
                })?;
            Some(VmmStatePool::allocate_per_seq_merged(
                Arc::clone(&ctx),
                "per_seq_frames",
                layout,
                total_slots,
            )?)
        };

        Ok((
            Self {
                transfer: Mutex::new(TransferLane {
                    pre_copy_event,
                    post_copy_event,
                    stream: transfer_stream,
                }),
                cache_session_active: AtomicBool::new(false),
                paged_pool: None,
                paged_plane_names,
                per_seq_pool,
                per_seq_plane_names,
                ctx,
            },
            paged,
        ))
    }

    /// Context owning these permanent VMM allocations.
    pub fn context(&self) -> &Arc<CudaContext> {
        &self.ctx
    }

    /// Merged Page-First VMM pool backing all declared `StateKind::Paged` planes.
    pub fn paged_pool(&self) -> Option<&VmmStatePool> {
        self.paged_pool.as_ref()
    }

    /// Merged VMM pool backing all declared `StateKind::PerSeq` planes (slot 0 reserved).
    pub fn per_seq_pool(&self) -> Option<&VmmStatePool> {
        self.per_seq_pool.as_ref()
    }

    /// Looks up the permanent VMM state pool backing declared state `name`.
    pub fn state(&self, name: &str) -> Option<&VmmStatePool> {
        if self.paged_plane_names.contains(name) {
            return self.paged_pool.as_ref();
        }
        if self.per_seq_plane_names.contains(name) {
            return self.per_seq_pool.as_ref();
        }
        None
    }

    /// Returns the permanent fixed GPU base pointer for declared state `name`.
    pub fn state_base_ptr(&self, name: &str) -> Result<u64, CudaError> {
        if self.paged_plane_names.contains(name)
            && let Some(ref paged) = self.paged_pool
        {
            return paged.plane_base_ptr(name);
        }
        if self.per_seq_plane_names.contains(name)
            && let Some(ref per_seq) = self.per_seq_pool
        {
            return per_seq.plane_base_ptr(name);
        }
        Err(CudaError::verify(
            format!("states.{name}"),
            "declared resident state pool",
            "missing",
            "state pool missing from StatePools",
        ))
    }

    /// Snapshot of all permanent state device base pointers (for `swap_graph` stability checks).
    pub fn state_device_ptrs(&self) -> BTreeMap<String, u64> {
        let mut ptrs = BTreeMap::new();
        if let Some(ref paged) = self.paged_pool {
            for name in &self.paged_plane_names {
                if let Ok(ptr) = paged.plane_base_ptr(name) {
                    ptrs.insert(name.clone(), ptr);
                }
            }
        }
        if let Some(ref per_seq) = self.per_seq_pool {
            for name in &self.per_seq_plane_names {
                if let Ok(ptr) = per_seq.plane_base_ptr(name) {
                    ptrs.insert(name.clone(), ptr);
                }
            }
        }
        ptrs
    }

    pub(crate) fn try_acquire_cache_session_lock(&self) -> Result<(), CudaError> {
        self.cache_session_active
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .map(|_| ())
            .map_err(|_| {
                CudaError::caller_api(
                    "CacheSession::open",
                    "at most one active CacheSession per StatePools",
                    "concurrent or re-entrant cache session",
                    "the permanent external VMM state slabs cannot be simultaneously borrowed by two VeriCache sessions",
                )
            })
    }

    pub(crate) fn release_cache_session_lock(&self) {
        self.cache_session_active.store(false, Ordering::Release);
    }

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

    pub(crate) fn transfer_stream_raw_addr(&self) -> usize {
        let lane = self
            .transfer
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        lane.stream.raw_addr()
    }

    /// Executes a pure-CPU [`CopyPlan`] (with empty `wait_events`) on the dedicated transfer
    /// stream and synchronizes it.
    pub fn apply_copy_plan(&self, plan: &CopyPlan) -> Result<(), CudaError> {
        if !plan.wait_events.is_empty() {
            return Err(CudaError::caller_api(
                "StatePools::apply_copy_plan",
                "empty CopyPlan::wait_events (use CacheSession::apply_copy_plan for EventFence-guarded plans)",
                format!("{} wait_events", plan.wait_events.len()),
                "StatePools cannot wait on opaque VeriCache EventFences without a CacheSession",
            ));
        }
        self.apply_copy_plan_with_wait(plan, || Ok(()))
    }

    pub(crate) fn apply_copy_plan_with_wait(
        &self,
        plan: &CopyPlan,
        wait_fn: impl FnOnce() -> Result<(), CudaError>,
    ) -> Result<(), CudaError> {
        if plan.is_empty() {
            return Ok(());
        }
        let lane = self
            .transfer
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let mut res = wait_fn();
        if res.is_ok()
            && let Some(ref paged) = self.paged_pool
        {
            res = paged.enqueue_copy_plan(plan, &lane.stream);
        }
        if res.is_ok()
            && let Some(ref per_seq) = self.per_seq_pool
        {
            res = per_seq.enqueue_copy_plan(plan, &lane.stream);
        }
        let sync_res = lane.stream.synchronize();
        res?;
        sync_res
    }

    /// Executes a pure-CPU [`CopyPlan`] (with empty `wait_events`) asynchronously on the
    /// dedicated transfer stream using a non-blocking bidirectional CUDA event fence against
    /// `compute_stream`.
    pub fn apply_copy_plan_async(
        &self,
        plan: &CopyPlan,
        compute_stream: ComputeStreamRef<'_>,
    ) -> Result<(), CudaError> {
        if !std::ptr::eq(compute_stream.state_pools, self) {
            return Err(CudaError::caller_api(
                "StatePools::apply_copy_plan_async",
                "ComputeStreamRef belonging to this StatePools",
                "ComputeStreamRef from a different StatePools instance",
                "cannot fence CopyPlan against a compute stream from an unrelated Engine",
            ));
        }
        self.apply_copy_plan_async_on_stream(plan, compute_stream.stream)
    }

    pub(crate) fn apply_copy_plan_async_on_stream(
        &self,
        plan: &CopyPlan,
        compute_stream: &CudaStream,
    ) -> Result<(), CudaError> {
        if !plan.wait_events.is_empty() {
            return Err(CudaError::caller_api(
                "StatePools::apply_copy_plan_async",
                "empty CopyPlan::wait_events (use CacheSession::apply_copy_plan_async for EventFence-guarded plans)",
                format!("{} wait_events", plan.wait_events.len()),
                "StatePools cannot wait on opaque VeriCache EventFences without a CacheSession",
            ));
        }
        self.apply_copy_plan_async_with_wait(plan, compute_stream, || Ok(()))
    }

    pub(crate) fn apply_copy_plan_async_with_wait(
        &self,
        plan: &CopyPlan,
        compute_stream: &CudaStream,
        wait_fn: impl FnOnce() -> Result<(), CudaError>,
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
            wait_fn()?;
            if let Some(ref paged) = self.paged_pool {
                paged.enqueue_copy_plan(plan, &lane.stream)?;
            }
            if let Some(ref per_seq) = self.per_seq_pool {
                per_seq.enqueue_copy_plan(plan, &lane.stream)?;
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
