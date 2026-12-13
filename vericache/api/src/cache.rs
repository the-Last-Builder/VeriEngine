//! Safe, deterministic multi-arena 4-tier `VeriCache` facade over verified `DriverGate`.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Weak};

use vericache_drivers::sys::nvme_ffi::open_path_direct;
use vericache_drivers::{
    DriverError, DriverGate, ExternalStream, HostAddr, HostSlab, QpEndpointFrame, SlotStateView,
    StreamId, TcpChannel,
};
use vericache_kernel::rdma::wire_cap::{CapWireFrame, GrantCapFrame, RevokeFenceFrame};
use vericache_kernel::slot::MutTicket;
use vericache_kernel::timeline::FenceId;
use vericache_kernel::types as ktypes;
use vericache_kernel::types::{
    ObjectKey, STATE_PUBLISHED, ScopedKey, SlabId, SlotState, SubRange, TenantId, Ticket, TierId,
    TierKind,
};

use crate::config::{
    CacheConfig, GpuBacking, HostBacking, NvmeBacking, PolicyConfig, RoSlabBacking, RoSlabConfig,
    TenantQuota,
};
use crate::handles::{
    BlockRef, BlockRefInner, DropInbox, DropNotice, EventFence, MutBlock, PullHandle, StageHandle,
};
use crate::policy::{KeyTuple, PolicyState, tier_code};
use crate::staging::{StageDag, StagePhase, StageSpec};
use crate::types::{
    ArenaId, BlockPresence, BlockState, CacheError, CopyOutcome, EvictMode, FreeFence,
    FreezeOutcome, PeerEndpoint, PeerId, PollReport, ResidentEntry, SealMode, StageStatus,
    SyncToken, TierMask, TierStats, TransferOpts, map_driver_err,
};

const VIRTUAL_STREAM_BASE: u32 = 0x8000_0000;

/// Monotonic node-id generator for local (non-RDMA) instances so multiple caches in one process
/// never collide on `DriverGate`'s process-unique `NodeId` claim table.
static NEXT_LOCAL_NODE: AtomicU64 = AtomicU64::new(0x0001_0000_0000_0000);

struct ArenaEntry {
    kernel_arena: ktypes::ArenaId,
    block_size: usize,
    reserved_prefix_blocks: u32,
    gpu_tier: Option<(TierId, u32)>,
    dram_tier: Option<(TierId, u32)>,
    nvme_tier: Option<(TierId, u32)>,
}

impl ArenaEntry {
    fn tier_info(&self, tier: TierKind) -> Option<(TierId, u32)> {
        match tier {
            TierKind::Gpu => self.gpu_tier,
            TierKind::Dram => self.dram_tier,
            TierKind::Nvme => self.nvme_tier,
        }
    }

    fn tier_id(&self, tier: TierKind) -> Option<TierId> {
        self.tier_info(tier).map(|(tid, _)| tid)
    }
}

struct VirtualStream {
    next_seq: u64,
    confirmed_seq: u64,
}

struct VirtualQuarantineEntry {
    arena: ArenaId,
    tier: TierKind,
    timeline: u16,
    seq: u64,
    ticket: MutTicket,
}

struct VirtualPendingSeal {
    arena: ArenaId,
    tier: TierKind,
    tenant: TenantId,
    key: ObjectKey,
    timeline: u16,
    seq: u64,
    mut_ticket: MutTicket,
    weak_ref: Weak<BlockRefInner>,
    vstate: Arc<AtomicU8>,
    unlink_on_publish: bool,
    cold_band: bool,
}

struct InFlightSeal {
    block: BlockRef,
    unlink_on_publish: bool,
    cold_band: bool,
}

struct PendingDemotion {
    tenant: TenantId,
    arena: ArenaId,
    src_tier: TierKind,
    dst_tier: TierKind,
    key: ObjectKey,
    dst_block: BlockRef,
}

enum PullState {
    Pending(BlockRef),
    Ready(BlockRef),
    Failed(CacheError),
}

/// Safe, deterministic multi-arena 4-tier persistent storage cache backed by the formally
/// verified `vericache-tokens`, `vericache-kernel`, and `vericache-drivers` stack.
pub struct VeriCache {
    gate: Option<DriverGate>,
    drop_inbox: Arc<DropInbox>,
    state_view: SlotStateView,
    arenas: BTreeMap<ArenaId, ArenaEntry>,
    tier_to_caller: BTreeMap<u16, (ArenaId, TierKind)>,
    reserved_tickets: Vec<MutTicket>,
    gpu_device_id: Option<u32>,
    internal_stream: Option<StreamId>,
    stream_by_timeline: BTreeMap<u16, StreamId>,
    mut_access_stream: BTreeMap<u32, StreamId>,
    gpu_confirmed_seq: BTreeMap<u16, u64>,
    auto_release_fences: BTreeMap<(u32, u32), Option<(u16, u64)>>,
    virtual_streams: Vec<VirtualStream>,
    virtual_slot_sync: BTreeMap<u32, (u16, u64)>,
    virtual_quarantine: Vec<VirtualQuarantineEntry>,
    virtual_seals: BTreeMap<KeyTuple, VirtualPendingSeal>,
    in_flight_seals: BTreeMap<KeyTuple, InFlightSeal>,
    slot_to_in_flight: BTreeMap<u32, KeyTuple>,
    policy: PolicyState,
    stages: StageDag,
    demoting_keys: BTreeSet<KeyTuple>,
    pending_demotions: Vec<PendingDemotion>,
    pending_ro_gathers: BTreeMap<u64, Option<Result<usize, CacheError>>>,
    local_rdma_endpoint: Option<QpEndpointFrame>,
    inbound_grants: BTreeMap<u64, GrantCapFrame>,
    inbound_revokes: Vec<RevokeFenceFrame>,
    completed_rdma_binds: Vec<u64>,
    completed_rdma_revokes: Vec<u64>,
    pending_pulls: BTreeMap<u64, PullState>,
}

const _: fn() = || {
    fn assert_send<T: Send>() {}
    assert_send::<VeriCache>();
};

struct TierOccupancy {
    usages: BTreeMap<u32, u32>,
    pinned: BTreeSet<(u32, [u8; 32])>,
}

impl Drop for VeriCache {
    fn drop(&mut self) {
        self.teardown_inner();
    }
}

impl VeriCache {
    /// Opens a multi-arena `VeriCache` instance from `config`.
    pub fn open(config: CacheConfig) -> Result<Self, CacheError> {
        if config.arenas.is_empty() {
            return Err(CacheError::InvalidConfig {
                detail: "at least one arena must be configured".to_owned(),
            });
        }
        if config.version_quota == 0 {
            return Err(CacheError::InvalidConfig {
                detail: "version_quota must be >= 1".to_owned(),
            });
        }

        let internal_node_id = if config.rdma.is_some() {
            config.node_id
        } else {
            NEXT_LOCAL_NODE.fetch_add(1, Ordering::Relaxed)
        };

        let mut gate = DriverGate::open(internal_node_id, config.version_quota)
            .map_err(|e| map_driver_err(e, "DriverGate::open"))?;

        let gpu_device_id = config.gpu_device.map(|g| g.device_id);
        let mut arenas = BTreeMap::new();
        let mut tier_to_caller = BTreeMap::new();
        let mut reserved_tickets = Vec::new();

        for arena_cfg in config.arenas {
            if arenas.contains_key(&arena_cfg.id) {
                return Err(CacheError::InvalidConfig {
                    detail: format!("duplicate arena id {}", arena_cfg.id.0),
                });
            }
            if arena_cfg.block_size == 0 {
                return Err(CacheError::InvalidConfig {
                    detail: format!("arena {} block_size must be > 0", arena_cfg.id.0),
                });
            }
            if arena_cfg.gpu.is_none() && arena_cfg.dram.is_none() && arena_cfg.nvme.is_none() {
                return Err(CacheError::InvalidConfig {
                    detail: format!("arena {} must configure at least one tier", arena_cfg.id.0),
                });
            }

            let kernel_arena = gate
                .register_arena(arena_cfg.block_size as u64)
                .map_err(|e| map_driver_err(e, "register_arena"))?;

            let mut gpu_tier = None;
            if let Some(gpu_cfg) = arena_cfg.gpu {
                if gpu_cfg.num_blocks <= arena_cfg.reserved_prefix_blocks {
                    return Err(CacheError::InvalidConfig {
                        detail: format!(
                            "arena {} GPU num_blocks ({}) must exceed reserved_prefix_blocks ({})",
                            arena_cfg.id.0, gpu_cfg.num_blocks, arena_cfg.reserved_prefix_blocks
                        ),
                    });
                }
                let dev_id = gpu_device_id.ok_or_else(|| CacheError::InvalidConfig {
                    detail: format!(
                        "arena {} configures a GPU tier without CacheConfig::gpu_device",
                        arena_cfg.id.0
                    ),
                })?;
                let (tid, first_slot) = match gpu_cfg.backing {
                    GpuBacking::Owned => gate
                        .register_arena_cuda(kernel_arena, dev_id, gpu_cfg.num_blocks)
                        .map_err(|e| map_driver_err(e, "register_arena_cuda"))?,
                    GpuBacking::External(ext) => gate
                        .register_arena_cuda_external(kernel_arena, dev_id, gpu_cfg.num_blocks, ext)
                        .map_err(|e| map_driver_err(e, "register_arena_cuda_external"))?,
                };
                for _ in 0..arena_cfg.reserved_prefix_blocks {
                    let tk = gate
                        .alloc_mut(kernel_arena, tid, TenantId::DEFAULT)
                        .map_err(|e| map_driver_err(e, "reserve GPU prefix slot"))?;
                    reserved_tickets.push(tk);
                }
                tier_to_caller.insert(tid.0, (arena_cfg.id, TierKind::Gpu));
                gpu_tier = Some((tid, first_slot.0));
            }

            let mut dram_tier = None;
            if let Some(dram_cfg) = arena_cfg.dram {
                if dram_cfg.num_blocks <= arena_cfg.reserved_prefix_blocks {
                    return Err(CacheError::InvalidConfig {
                        detail: format!(
                            "arena {} DRAM num_blocks ({}) must exceed reserved_prefix_blocks ({})",
                            arena_cfg.id.0, dram_cfg.num_blocks, arena_cfg.reserved_prefix_blocks
                        ),
                    });
                }
                let (tid, first_slot) = match dram_cfg.backing {
                    HostBacking::Owned { .. } => gate
                        .register_arena_host(kernel_arena, dram_cfg.num_blocks)
                        .map_err(|e| map_driver_err(e, "register_arena_host"))?,
                    HostBacking::External(ext) => gate
                        .register_arena_host_external(kernel_arena, dram_cfg.num_blocks, ext)
                        .map_err(|e| map_driver_err(e, "register_arena_host_external"))?,
                };
                for _ in 0..arena_cfg.reserved_prefix_blocks {
                    let tk = gate
                        .alloc_mut(kernel_arena, tid, TenantId::DEFAULT)
                        .map_err(|e| map_driver_err(e, "reserve DRAM prefix slot"))?;
                    reserved_tickets.push(tk);
                }
                tier_to_caller.insert(tid.0, (arena_cfg.id, TierKind::Dram));
                dram_tier = Some((tid, first_slot.0));
            }

            let mut nvme_tier = None;
            if let Some(nvme_cfg) = arena_cfg.nvme {
                if nvme_cfg.num_blocks <= arena_cfg.reserved_prefix_blocks {
                    return Err(CacheError::InvalidConfig {
                        detail: format!(
                            "arena {} NVMe num_blocks ({}) must exceed reserved_prefix_blocks ({})",
                            arena_cfg.id.0, nvme_cfg.num_blocks, arena_cfg.reserved_prefix_blocks
                        ),
                    });
                }
                let (tid, first_slot) = match nvme_cfg.backing {
                    NvmeBacking::TempDir(dir) => {
                        let dir_str = dir.to_str().ok_or_else(|| CacheError::InvalidConfig {
                            detail: "NVMe TempDir path must be valid UTF-8".to_owned(),
                        })?;
                        gate.register_arena_nvme_temp(kernel_arena, dir_str, nvme_cfg.num_blocks)
                            .map_err(|e| map_driver_err(e, "register_arena_nvme_temp"))?
                    }
                    NvmeBacking::Path {
                        path,
                        base_offset,
                        read_only,
                        create_if_missing,
                    } => {
                        let path_str = path.to_str().ok_or_else(|| CacheError::InvalidConfig {
                            detail: "NVMe path must be valid UTF-8".to_owned(),
                        })?;
                        gate.register_arena_nvme_path(
                            kernel_arena,
                            path_str,
                            base_offset,
                            nvme_cfg.num_blocks,
                            read_only,
                            create_if_missing,
                        )
                        .map_err(|e| map_driver_err(e, "register_arena_nvme_path"))?
                    }
                };
                for _ in 0..arena_cfg.reserved_prefix_blocks {
                    let tk = gate
                        .alloc_mut(kernel_arena, tid, TenantId::DEFAULT)
                        .map_err(|e| map_driver_err(e, "reserve NVMe prefix slot"))?;
                    reserved_tickets.push(tk);
                }
                tier_to_caller.insert(tid.0, (arena_cfg.id, TierKind::Nvme));
                nvme_tier = Some((tid, first_slot.0));
            }

            arenas.insert(
                arena_cfg.id,
                ArenaEntry {
                    kernel_arena,
                    block_size: arena_cfg.block_size,
                    reserved_prefix_blocks: arena_cfg.reserved_prefix_blocks,
                    gpu_tier,
                    dram_tier,
                    nvme_tier,
                },
            );
        }

        let internal_stream = if let Some(dev_id) = gpu_device_id {
            Some(
                gate.create_stream(dev_id)
                    .map_err(|e| map_driver_err(e, "create internal CUDA transfer stream"))?,
            )
        } else {
            None
        };

        let local_rdma_endpoint = if let Some(rdma_cfg) = config.rdma {
            let ep = gate
                .init_rdma_device(
                    rdma_cfg.device_name.as_deref(),
                    rdma_cfg.port,
                    rdma_cfg.gid_index,
                )
                .map_err(|e| map_driver_err(e, "init_rdma_device"))?;
            Some(ep)
        } else {
            None
        };

        let state_view = gate.slot_state_view();
        Ok(Self {
            gate: Some(gate),
            drop_inbox: DropInbox::new(),
            state_view,
            arenas,
            tier_to_caller,
            reserved_tickets,
            gpu_device_id,
            internal_stream,
            stream_by_timeline: BTreeMap::new(),
            mut_access_stream: BTreeMap::new(),
            gpu_confirmed_seq: BTreeMap::new(),
            auto_release_fences: BTreeMap::new(),
            virtual_streams: Vec::new(),
            virtual_slot_sync: BTreeMap::new(),
            virtual_quarantine: Vec::new(),
            virtual_seals: BTreeMap::new(),
            in_flight_seals: BTreeMap::new(),
            slot_to_in_flight: BTreeMap::new(),
            policy: PolicyState::new(config.policy),
            stages: StageDag::new(),
            demoting_keys: BTreeSet::new(),
            pending_demotions: Vec::new(),
            pending_ro_gathers: BTreeMap::new(),
            local_rdma_endpoint,
            inbound_grants: BTreeMap::new(),
            inbound_revokes: Vec::new(),
            completed_rdma_binds: Vec::new(),
            completed_rdma_revokes: Vec::new(),
            pending_pulls: BTreeMap::new(),
        })
    }

    /// Gracefully drains pending handles and tears down all backend resources deterministically.
    pub fn shutdown(mut self) -> Result<(), CacheError> {
        self.teardown_inner();
        Ok(())
    }

    fn teardown_inner(&mut self) {
        self.stages.clear_all();
        self.pending_demotions.clear();
        self.demoting_keys.clear();
        self.in_flight_seals.clear();
        self.slot_to_in_flight.clear();
        self.pending_pulls.clear();

        let v_seals = std::mem::take(&mut self.virtual_seals);
        let v_quar = std::mem::take(&mut self.virtual_quarantine);
        let reserved = std::mem::take(&mut self.reserved_tickets);
        let auto_fences = std::mem::take(&mut self.auto_release_fences);

        if let Some(gate) = self.gate.as_mut() {
            for (_, vseal) in v_seals {
                let _ = gate.free_mut(vseal.mut_ticket, None);
            }
            for entry in v_quar {
                let _ = gate.free_mut(entry.ticket, None);
            }
            for tk in reserved {
                let _ = gate.free_mut(tk, None);
            }
            for ((idx, generation), _) in auto_fences {
                let _ = gate.release_fence(FenceId {
                    index: idx,
                    generation,
                });
            }
        }
        self.drain_drop_inbox();
        if let Some(gate) = self.gate.take() {
            gate.shutdown();
        }
    }

    fn gate(&self) -> Result<&DriverGate, CacheError> {
        self.gate.as_ref().ok_or_else(|| CacheError::Driver {
            detail: "VeriCache is already shut down".to_owned(),
        })
    }

    fn gate_mut(&mut self) -> Result<&mut DriverGate, CacheError> {
        self.gate.as_mut().ok_or_else(|| CacheError::Driver {
            detail: "VeriCache is already shut down".to_owned(),
        })
    }

    fn resolve_tier(
        &self,
        arena: ArenaId,
        tier: TierKind,
    ) -> Result<(ktypes::ArenaId, TierId), CacheError> {
        let entry = self
            .arenas
            .get(&arena)
            .ok_or_else(|| CacheError::NotFound {
                detail: format!("unknown arena {}", arena.0),
            })?;
        let tid = entry.tier_id(tier).ok_or_else(|| CacheError::NotFound {
            detail: format!("tier {tier:?} is not configured on arena {}", arena.0),
        })?;
        Ok((entry.kernel_arena, tid))
    }

    fn scoped_key(
        &self,
        tenant: TenantId,
        arena: ArenaId,
        key: ObjectKey,
    ) -> Result<ScopedKey, CacheError> {
        let entry = self
            .arenas
            .get(&arena)
            .ok_or_else(|| CacheError::NotFound {
                detail: format!("unknown arena {}", arena.0),
            })?;
        Ok(ScopedKey::new(tenant, entry.kernel_arena, key))
    }

    fn key_tuple(tenant: TenantId, arena: ArenaId, tier: TierKind, key: ObjectKey) -> KeyTuple {
        (tenant.0, arena.0, tier_code(tier), key.0)
    }

    fn is_virtual_stream(stream: StreamId) -> bool {
        stream.0 >= VIRTUAL_STREAM_BASE
    }

    fn virtual_stream_index(stream: StreamId) -> Option<usize> {
        stream
            .0
            .checked_sub(VIRTUAL_STREAM_BASE)
            .map(|i| i as usize)
    }

    fn is_virtual_seq_retired(&self, timeline: u16, seq: u64) -> bool {
        self.virtual_streams
            .get(timeline as usize)
            .is_none_or(|vs| seq <= vs.confirmed_seq)
    }

    fn drain_drop_inbox(&mut self) {
        let mut notices = Vec::new();
        self.drop_inbox.drain_into(&mut notices);
        if notices.is_empty() {
            return;
        }
        let mut reclaim_targets: BTreeSet<(ArenaId, u8)> = BTreeSet::new();
        for notice in notices {
            match notice {
                DropNotice::Unpin(ticket) => {
                    if let Some(gate) = self.gate.as_mut() {
                        let _ = gate.release_pin(ticket);
                    }
                }
                DropNotice::FreeMut {
                    ticket,
                    arena,
                    tier,
                    stream,
                } => {
                    let slot_raw = ticket.slot().0;
                    if let Some((v_tl, v_seq)) = self.virtual_slot_sync.remove(&slot_raw)
                        && !self.is_virtual_seq_retired(v_tl, v_seq)
                    {
                        self.virtual_quarantine.push(VirtualQuarantineEntry {
                            arena,
                            tier,
                            timeline: v_tl,
                            seq: v_seq,
                            ticket,
                        });
                        continue;
                    }
                    if let Some(vs) = stream
                        && Self::is_virtual_stream(vs)
                        && let Some(idx) = Self::virtual_stream_index(vs)
                        && let Some(st) = self.virtual_streams.get_mut(idx)
                    {
                        let seq = st.next_seq;
                        st.next_seq = st.next_seq.saturating_add(1);
                        self.virtual_quarantine.push(VirtualQuarantineEntry {
                            arena,
                            tier,
                            timeline: idx as u16,
                            seq,
                            ticket,
                        });
                        continue;
                    }
                    let real_stream = stream
                        .filter(|s| !Self::is_virtual_stream(*s))
                        .or_else(|| self.mut_access_stream.remove(&slot_raw));
                    self.free_mut_ticket_inner(ticket, real_stream);
                    if real_stream.is_none() {
                        reclaim_targets.insert((arena, tier_code(tier)));
                    }
                }
                DropNotice::ReleaseFence(fid) => {
                    if let Some(gate) = self.gate.as_mut() {
                        let _ = gate.release_fence(fid);
                    }
                }
            }
        }
        for (arena, tc) in reclaim_targets {
            let tier = match tc {
                0 => TierKind::Gpu,
                1 => TierKind::Dram,
                _ => TierKind::Nvme,
            };
            let _ = self.reclaim_inner(arena, tier, 64);
        }
    }

    fn free_mut_ticket_inner(&mut self, ticket: MutTicket, real_stream: Option<StreamId>) {
        if let Some(gate) = self.gate.as_mut() {
            let _ = gate.free_mut(ticket, real_stream);
            if let Some(sid) = real_stream
                && let Ok(fid) = gate.record_fence(sid)
            {
                self.auto_release_fences
                    .insert((fid.index, fid.generation), None);
            }
        }
    }

    fn reclaim_inner(&mut self, arena: ArenaId, tier: TierKind, max_blocks: usize) -> usize {
        if max_blocks == 0 {
            return 0;
        }
        let Ok((ka, tid)) = self.resolve_tier(arena, tier) else {
            return 0;
        };
        let Some(gate) = self.gate.as_mut() else {
            return 0;
        };
        gate.reclaim(ka, tid, max_blocks).unwrap_or(0)
    }

    // =========================================================================
    // Policy & Multi-Tenant Quotas
    // =========================================================================

    /// Updates tier cascading policy knobs at runtime.
    pub fn set_policy(&mut self, policy: PolicyConfig) {
        self.policy.set_config(policy);
    }

    /// Returns the active tier cascading policy configuration.
    pub fn policy(&self) -> PolicyConfig {
        self.policy.config()
    }

    /// Configures per-`(TenantId, ArenaId, TierKind)` storage quota guardrails.
    pub fn set_tenant_quota(
        &mut self,
        tenant: TenantId,
        arena: ArenaId,
        tier: TierKind,
        quota: TenantQuota,
    ) -> Result<(), CacheError> {
        let _ = self.resolve_tier(arena, tier)?;
        self.policy.set_tenant_quota(tenant, arena, tier, quota)
    }

    /// Queries the configured quota for `(tenant, arena, tier)`, if any.
    pub fn tenant_quota(
        &self,
        tenant: TenantId,
        arena: ArenaId,
        tier: TierKind,
    ) -> Option<TenantQuota> {
        self.policy.tenant_quota(tenant, arena, tier)
    }

    /// Returns the number of published blocks currently attributed to `(tenant, arena, tier)`.
    pub fn tenant_usage(&self, tenant: TenantId, arena: ArenaId, tier: TierKind) -> u32 {
        let Ok((ka, tid)) = self.resolve_tier(arena, tier) else {
            return 0;
        };
        self.gate
            .as_ref()
            .map_or(0, |g| g.tenant_usage(tenant, ka, tid))
    }

    fn collect_tier_occupancy(&self, arena: ArenaId, tier: TierKind) -> TierOccupancy {
        let mut usages = BTreeMap::new();
        let mut pinned = BTreeSet::new();
        let Ok((ka, tid)) = self.resolve_tier(arena, tier) else {
            return TierOccupancy { usages, pinned };
        };
        let Some(gate) = self.gate.as_ref() else {
            return TierOccupancy { usages, pinned };
        };
        if let Ok(slots) = gate.snapshot_resident(ka, tid) {
            for rs in slots {
                if rs.state == SlotState::Published {
                    let count = usages.entry(rs.key.tenant.0).or_insert(0u32);
                    *count = count.saturating_add(1);
                    if rs.pinned {
                        pinned.insert((rs.key.tenant.0, rs.key.key.0));
                    }
                }
            }
        }
        TierOccupancy { usages, pinned }
    }

    fn collect_tenant_usages(&self, arena: ArenaId, tier: TierKind) -> BTreeMap<u32, u32> {
        self.collect_tier_occupancy(arena, tier).usages
    }

    // =========================================================================
    // Streams, Sync Watermarks, Fences & Read Protection
    // =========================================================================

    /// Registers an external CUDA stream (or a pure-CPU virtual stream when no GPU device is configured).
    pub fn register_stream(&mut self, stream: ExternalStream) -> Result<StreamId, CacheError> {
        if let Some(dev_id) = self.gpu_device_id {
            let sid = self
                .gate_mut()?
                .register_external_stream(dev_id, stream)
                .map_err(|e| map_driver_err(e, "register_external_stream"))?;
            Ok(sid)
        } else {
            let idx = self.virtual_streams.len();
            if idx >= (u32::MAX - VIRTUAL_STREAM_BASE) as usize {
                return Err(CacheError::Busy {
                    detail: "virtual stream table exhausted".to_owned(),
                });
            }
            self.virtual_streams.push(VirtualStream {
                next_seq: 1,
                confirmed_seq: 0,
            });
            Ok(StreamId(VIRTUAL_STREAM_BASE + idx as u32))
        }
    }

    /// Records a stream completion watermark token for read-retirement protection.
    pub fn record_sync(&mut self, stream: StreamId) -> Result<SyncToken, CacheError> {
        if Self::is_virtual_stream(stream) {
            let idx =
                Self::virtual_stream_index(stream).ok_or_else(|| CacheError::InvalidArgument {
                    detail: format!("invalid virtual stream {}", stream.0),
                })?;
            let vs =
                self.virtual_streams
                    .get_mut(idx)
                    .ok_or_else(|| CacheError::InvalidArgument {
                        detail: format!("unknown virtual stream {}", stream.0),
                    })?;
            let seq = vs.next_seq;
            vs.next_seq = vs.next_seq.saturating_add(1);
            return Ok(SyncToken {
                timeline: idx as u16,
                seq,
                virtual_stream: true,
            });
        }
        let (tk, fid) = {
            let gate = self.gate_mut()?;
            let tk = gate
                .record_sync(stream)
                .map_err(|e| map_driver_err(e, "record_sync"))?;
            let fid = gate
                .record_fence(stream)
                .map_err(|e| map_driver_err(e, "record_sync auto-fence"))?;
            (tk, fid)
        };
        self.stream_by_timeline.insert(tk.timeline, stream);
        self.auto_release_fences
            .insert((fid.index, fid.generation), Some((tk.timeline, tk.seq)));
        Ok(SyncToken {
            timeline: tk.timeline,
            seq: tk.seq,
            virtual_stream: false,
        })
    }

    /// Returns `true` once `token` has been observed completed during [`Self::poll`].
    pub fn is_sync_retired(&self, token: SyncToken) -> bool {
        if token.virtual_stream {
            self.is_virtual_seq_retired(token.timeline, token.seq)
        } else {
            self.gpu_confirmed_seq
                .get(&token.timeline)
                .is_some_and(|&conf| token.seq <= conf)
        }
    }

    /// Records an opaque completion [`EventFence`] on `stream`, or returns `Ok(None)` on CPU virtual streams.
    pub fn record_fence(&mut self, stream: StreamId) -> Result<Option<EventFence>, CacheError> {
        if Self::is_virtual_stream(stream) {
            let idx =
                Self::virtual_stream_index(stream).ok_or_else(|| CacheError::InvalidArgument {
                    detail: format!("invalid virtual stream {}", stream.0),
                })?;
            if idx >= self.virtual_streams.len() {
                return Err(CacheError::InvalidArgument {
                    detail: format!("unknown virtual stream {}", stream.0),
                });
            }
            return Ok(None);
        }
        let fid = self
            .gate_mut()?
            .record_fence(stream)
            .map_err(|e| map_driver_err(e, "record_fence"))?;
        Ok(Some(EventFence::new(fid, Arc::clone(&self.drop_inbox))))
    }

    /// Fail-closed multi-fence stream wait (zero raw `CUevent` handle exposure).
    pub fn stream_wait_fences(
        &self,
        stream: StreamId,
        fences: &[EventFence],
    ) -> Result<(), CacheError> {
        if fences.is_empty() || Self::is_virtual_stream(stream) {
            return Ok(());
        }
        let ids: Vec<FenceId> = fences.iter().map(EventFence::fence_id).collect();
        self.gate()?
            .stream_wait_fences(stream, &ids)
            .map_err(|e| map_driver_err(e, "stream_wait_fences"))
    }

    /// Records a stream read watermark protecting a pinned [`BlockRef`] under Observed Reclamation.
    pub fn record_read(&mut self, block: &BlockRef, sync: SyncToken) {
        if sync.virtual_stream {
            let slot_raw = block.slot_id().0;
            let update = !matches!(
                self.virtual_slot_sync.get(&slot_raw),
                Some(&(tl, seq)) if tl == sync.timeline && seq >= sync.seq
            );
            if update {
                self.virtual_slot_sync
                    .insert(slot_raw, (sync.timeline, sync.seq));
            }
            return;
        }
        let tk = Ticket {
            timeline: sync.timeline,
            seq: sync.seq,
        };
        if let Some(gate) = self.gate.as_mut() {
            block.with_ticket(|pin_opt| {
                if let Some(pin) = pin_opt {
                    let _ = gate.record_read(pin, tk);
                }
            });
        }
    }

    /// Records a stream read watermark across a batch of pinned blocks.
    pub fn record_reads(&mut self, blocks: &[&BlockRef], sync: SyncToken) {
        for block in blocks {
            self.record_read(block, sync);
        }
    }

    /// Records an active stream access on a writable [`MutBlock`] so premature reclamation is blocked
    /// until `sync` retires even if the block is dropped without calling `free_mut`.
    pub fn record_mut_access(&mut self, block: &MutBlock, sync: SyncToken) {
        let slot_raw = block.slot_id().0;
        if sync.virtual_stream {
            let update = !matches!(
                self.virtual_slot_sync.get(&slot_raw),
                Some(&(tl, seq)) if tl == sync.timeline && seq >= sync.seq
            );
            if update {
                self.virtual_slot_sync
                    .insert(slot_raw, (sync.timeline, sync.seq));
            }
        } else if let Some(&sid) = self.stream_by_timeline.get(&sync.timeline) {
            self.mut_access_stream.insert(slot_raw, sid);
        }
    }

    // =========================================================================
    // Mutable Allocation, Host I/O, Sealing & Unsealed Free
    // =========================================================================

    /// Allocates a `Mutable` block in `(arena, tier)` for `TenantId::DEFAULT`.
    pub fn alloc_mut(&mut self, arena: ArenaId, tier: TierKind) -> Result<MutBlock, CacheError> {
        self.alloc_mut_for_tenant(TenantId::DEFAULT, arena, tier)
    }

    /// Allocates a `Mutable` block in `(arena, tier)` for `tenant`, enforcing hard tenant quota.
    pub fn alloc_mut_for_tenant(
        &mut self,
        tenant: TenantId,
        arena: ArenaId,
        tier: TierKind,
    ) -> Result<MutBlock, CacheError> {
        self.drain_drop_inbox();
        let (ka, tid) = self.resolve_tier(arena, tier)?;
        let usage = self.tenant_usage(tenant, arena, tier);
        self.policy.check_hard_quota(tenant, arena, tier, usage)?;

        let ticket = match self.gate_mut()?.alloc_mut(ka, tid, tenant) {
            Ok(tk) => tk,
            Err(DriverError::Busy) => {
                let _ = self.reclaim_inner(arena, tier, 64);
                self.gate_mut()?
                    .alloc_mut(ka, tid, tenant)
                    .map_err(|e| match e {
                        DriverError::Busy => CacheError::TierFull { arena, tier },
                        other => map_driver_err(other, "alloc_mut"),
                    })?
            }
            Err(other) => return Err(map_driver_err(other, "alloc_mut")),
        };
        Ok(MutBlock::new(
            ticket,
            arena,
            tier,
            tenant,
            Arc::clone(&self.drop_inbox),
        ))
    }

    /// Allocates a `Mutable` block using same-FIFO-stream ordered handoff (zero host wait).
    pub fn alloc_mut_ordered_handoff(
        &mut self,
        tenant: TenantId,
        arena: ArenaId,
        tier: TierKind,
        stream: StreamId,
    ) -> Result<MutBlock, CacheError> {
        if Self::is_virtual_stream(stream) {
            return self.alloc_mut_for_tenant(tenant, arena, tier);
        }
        self.drain_drop_inbox();
        let (ka, tid) = self.resolve_tier(arena, tier)?;
        let usage = self.tenant_usage(tenant, arena, tier);
        self.policy.check_hard_quota(tenant, arena, tier, usage)?;

        let ticket = self
            .gate_mut()?
            .alloc_mut_ordered_handoff(ka, tid, tenant, stream)
            .map_err(|e| match e {
                DriverError::Busy => CacheError::TierFull { arena, tier },
                other => map_driver_err(other, "alloc_mut_ordered_handoff"),
            })?;
        Ok(MutBlock::new(
            ticket,
            arena,
            tier,
            tenant,
            Arc::clone(&self.drop_inbox),
        ))
    }

    /// Writes bytes into a writable Host DRAM block at `[offset, offset + data.len())`.
    pub fn write_mut_host(
        &self,
        block: &MutBlock,
        offset: usize,
        data: &[u8],
    ) -> Result<(), CacheError> {
        let ticket = block.ticket().ok_or_else(|| CacheError::InvalidArgument {
            detail: "MutBlock ticket already consumed".to_owned(),
        })?;
        self.gate()?
            .write_mut_host(ticket, offset, data)
            .map_err(|e| map_driver_err(e, "write_mut_host"))
    }

    /// Reads bytes from a writable Host DRAM block at `[offset, offset + out.len())`.
    pub fn read_mut_host(
        &self,
        block: &MutBlock,
        offset: usize,
        out: &mut [u8],
    ) -> Result<(), CacheError> {
        let ticket = block.ticket().ok_or_else(|| CacheError::InvalidArgument {
            detail: "MutBlock ticket already consumed".to_owned(),
        })?;
        self.gate()?
            .read_mut_host(ticket, offset, out)
            .map_err(|e| map_driver_err(e, "read_mut_host"))
    }

    /// Reads bytes from a pinned Host DRAM block at `[offset, offset + out.len())`.
    pub fn read_host(
        &self,
        block: &BlockRef,
        offset: usize,
        out: &mut [u8],
    ) -> Result<(), CacheError> {
        let gate = self.gate()?;
        block.with_ticket(|pin_opt| {
            let pin = pin_opt.ok_or_else(|| CacheError::Busy {
                detail: "Host block is still virtually sealing before poll".to_owned(),
            })?;
            gate.read_pin_host(pin, offset, out)
                .map_err(|e| map_driver_err(e, "read_pin_host"))
        })
    }

    /// Releases an unsealed [`MutBlock`] immediately or behind a CUDA stream fence.
    pub fn free_mut(&mut self, block: MutBlock, fence: FreeFence) -> Result<(), CacheError> {
        let arena = block.arena();
        let tier = block.tier();
        let drop_stream = block.drop_stream();
        let Some(ticket) = block.take_ticket() else {
            return Ok(());
        };
        let slot_raw = ticket.slot().0;
        let stream_opt = match fence {
            FreeFence::Immediate => drop_stream,
            FreeFence::OnStream(s) => Some(s),
        };

        if let Some((v_tl, v_seq)) = self.virtual_slot_sync.remove(&slot_raw)
            && !self.is_virtual_seq_retired(v_tl, v_seq)
        {
            self.virtual_quarantine.push(VirtualQuarantineEntry {
                arena,
                tier,
                timeline: v_tl,
                seq: v_seq,
                ticket,
            });
            return Ok(());
        }
        if let Some(vs) = stream_opt
            && Self::is_virtual_stream(vs)
            && let Some(idx) = Self::virtual_stream_index(vs)
            && let Some(st) = self.virtual_streams.get_mut(idx)
        {
            let seq = st.next_seq;
            st.next_seq = st.next_seq.saturating_add(1);
            self.virtual_quarantine.push(VirtualQuarantineEntry {
                arena,
                tier,
                timeline: idx as u16,
                seq,
                ticket,
            });
            return Ok(());
        }

        let real_stream = stream_opt
            .filter(|s| !Self::is_virtual_stream(*s))
            .or_else(|| self.mut_access_stream.remove(&slot_raw));
        self.free_mut_ticket_inner(ticket, real_stream);
        if real_stream.is_none() {
            let _ = self.reclaim_inner(arena, tier, 64);
        }
        Ok(())
    }

    /// Synchronously seals a `Mutable` block under `key`, publishing immediately.
    pub fn freeze_sync(
        &mut self,
        block: MutBlock,
        key: ObjectKey,
        mode: SealMode,
    ) -> Result<FreezeOutcome, (CacheError, MutBlock)> {
        self.freeze_inner(block, key, None, mode)
    }

    /// Asynchronously seals a `Mutable` block under `key`, ordered behind `stream`.
    pub fn freeze_async(
        &mut self,
        block: MutBlock,
        key: ObjectKey,
        stream: StreamId,
        mode: SealMode,
    ) -> Result<FreezeOutcome, (CacheError, MutBlock)> {
        self.freeze_inner(block, key, Some(stream), mode)
    }

    fn freeze_inner(
        &mut self,
        block: MutBlock,
        key: ObjectKey,
        stream: Option<StreamId>,
        mode: SealMode,
    ) -> Result<FreezeOutcome, (CacheError, MutBlock)> {
        self.drain_drop_inbox();
        let arena = block.arena();
        let tier = block.tier();
        let tenant = block.tenant();
        let tuple = Self::key_tuple(tenant, arena, tier, key);

        let (ka, tid) = match self.resolve_tier(arena, tier) {
            Ok(v) => v,
            Err(e) => return Err((e, block)),
        };
        let sk = ScopedKey::new(tenant, ka, key);

        // 1. Check in-flight virtual or hardware seals first to prevent concurrent duplicate Sealing.
        if let Some(vseal) = self.virtual_seals.get(&tuple)
            && !vseal.unlink_on_publish
            && let Some(inner) = vseal.weak_ref.upgrade()
        {
            match mode {
                SealMode::InsertIfAbsent => {
                    let existing = BlockRef::from_inner(inner);
                    let fence = stream.map_or(FreeFence::Immediate, FreeFence::OnStream);
                    let _ = self.free_mut(block, fence);
                    return Ok(FreezeOutcome {
                        ready_fence: existing.ready_fence(),
                        block: existing,
                        deduplicated: true,
                    });
                }
                SealMode::Overwrite => {
                    return Err((
                        CacheError::Busy {
                            detail: format!("key is currently sealing on arena {}", arena.0),
                        },
                        block,
                    ));
                }
            }
        }
        if let Some(iseal) = self.in_flight_seals.get(&tuple)
            && !iseal.unlink_on_publish
        {
            match mode {
                SealMode::InsertIfAbsent => {
                    let existing = iseal.block.clone();
                    let fence = stream.map_or(FreeFence::Immediate, FreeFence::OnStream);
                    let _ = self.free_mut(block, fence);
                    return Ok(FreezeOutcome {
                        ready_fence: existing.ready_fence(),
                        block: existing,
                        deduplicated: true,
                    });
                }
                SealMode::Overwrite => {
                    return Err((
                        CacheError::Busy {
                            detail: format!("key is currently sealing on arena {}", arena.0),
                        },
                        block,
                    ));
                }
            }
        }

        // 2. Check existing Published replica in verified catalog.
        let existing_pin = match self.gate_mut() {
            Ok(g) => g.pin(sk, tid),
            Err(e) => return Err((e, block)),
        };
        match existing_pin {
            Ok(pin) => match mode {
                SealMode::InsertIfAbsent => {
                    let existing = BlockRef::new(
                        pin,
                        arena,
                        tier,
                        key,
                        tenant,
                        self.state_view.clone(),
                        None,
                        Arc::clone(&self.drop_inbox),
                    );
                    self.policy.on_touch(tenant, arena, tier, key);
                    let fence = stream.map_or(FreeFence::Immediate, FreeFence::OnStream);
                    let _ = self.free_mut(block, fence);
                    return Ok(FreezeOutcome {
                        block: existing,
                        deduplicated: true,
                        ready_fence: None,
                    });
                }
                SealMode::Overwrite => {
                    if let Some(gate) = self.gate.as_mut() {
                        let _ = gate.release_pin(pin);
                        match gate.evict(sk, tid, false) {
                            Ok(_) => {
                                self.policy.on_remove(tenant, arena, tier, key);
                            }
                            Err(DriverError::Busy) => {
                                return Err((
                                    CacheError::Pinned {
                                        detail: "cannot overwrite pinned block".to_owned(),
                                    },
                                    block,
                                ));
                            }
                            Err(e) => {
                                return Err((map_driver_err(e, "overwrite evict"), block));
                            }
                        }
                    }
                }
            },
            Err(DriverError::NotFound) => {}
            Err(e) => return Err((map_driver_err(e, "freeze catalog probe"), block)),
        }

        // 3. Handle pure-CPU virtual stream sealing (deferred until `poll()`).
        if let Some(vs) = stream
            && Self::is_virtual_stream(vs)
        {
            let idx = match Self::virtual_stream_index(vs) {
                Some(i) if i < self.virtual_streams.len() => i,
                _ => {
                    return Err((
                        CacheError::InvalidArgument {
                            detail: format!("unknown virtual stream {}", vs.0),
                        },
                        block,
                    ));
                }
            };
            if block.ticket().is_none() {
                return Err((
                    CacheError::InvalidArgument {
                        detail: "MutBlock ticket already consumed".to_owned(),
                    },
                    block,
                ));
            }
            let slot_id = block.slot_id();
            let slot_index = block.slot_index();
            let Some(mut_ticket) = block.take_ticket() else {
                return Err((
                    CacheError::InvalidArgument {
                        detail: "MutBlock ticket already consumed".to_owned(),
                    },
                    MutBlock::empty_consumed(
                        arena,
                        tier,
                        slot_id,
                        slot_index,
                        tenant,
                        Arc::clone(&self.drop_inbox),
                    ),
                ));
            };
            let seq = self.virtual_streams[idx].next_seq;
            self.virtual_streams[idx].next_seq = seq.saturating_add(1);
            let (bref, weak_ref, vstate) = BlockRef::new_virtual_sealing(
                slot_id,
                slot_index,
                arena,
                tier,
                key,
                tenant,
                self.state_view.clone(),
                Arc::clone(&self.drop_inbox),
            );
            self.virtual_seals.insert(
                tuple,
                VirtualPendingSeal {
                    arena,
                    tier,
                    tenant,
                    key,
                    timeline: idx as u16,
                    seq,
                    mut_ticket,
                    weak_ref,
                    vstate,
                    unlink_on_publish: false,
                    cold_band: false,
                },
            );
            return Ok(FreezeOutcome {
                block: bref,
                deduplicated: false,
                ready_fence: None,
            });
        }

        // 4. Verified `DriverGate::seal_mut` (synchronous or real CUDA stream).
        if block.ticket().is_none() {
            return Err((
                CacheError::InvalidArgument {
                    detail: "MutBlock ticket already consumed".to_owned(),
                },
                block,
            ));
        }
        let slot_id = block.slot_id();
        let slot_index = block.slot_index();
        let Some(mut_ticket) = block.take_ticket() else {
            return Err((
                CacheError::InvalidArgument {
                    detail: "MutBlock ticket already consumed".to_owned(),
                },
                MutBlock::empty_consumed(
                    arena,
                    tier,
                    slot_id,
                    slot_index,
                    tenant,
                    Arc::clone(&self.drop_inbox),
                ),
            ));
        };
        let (pin, fid_opt) = match self.gate_mut() {
            Ok(g) => match g.seal_mut(mut_ticket, sk, stream) {
                Ok(pair) => pair,
                Err(e) => {
                    return Err((
                        map_driver_err(e, "seal_mut"),
                        MutBlock::empty_consumed(
                            arena,
                            tier,
                            slot_id,
                            slot_index,
                            tenant,
                            Arc::clone(&self.drop_inbox),
                        ),
                    ));
                }
            },
            Err(e) => {
                return Err((
                    e,
                    MutBlock::new(
                        mut_ticket,
                        arena,
                        tier,
                        tenant,
                        Arc::clone(&self.drop_inbox),
                    ),
                ));
            }
        };

        let ready_fence = fid_opt.map(|fid| EventFence::new(fid, Arc::clone(&self.drop_inbox)));
        let bref = BlockRef::new(
            pin,
            arena,
            tier,
            key,
            tenant,
            self.state_view.clone(),
            ready_fence.clone(),
            Arc::clone(&self.drop_inbox),
        );
        if stream.is_none() {
            self.policy.on_insert(tenant, arena, tier, key, false);
        } else {
            self.in_flight_seals.insert(
                tuple,
                InFlightSeal {
                    block: bref.clone(),
                    unlink_on_publish: false,
                    cold_band: false,
                },
            );
            self.slot_to_in_flight.insert(slot_id.0, tuple);
        }
        Ok(FreezeOutcome {
            block: bref,
            deduplicated: false,
            ready_fence,
        })
    }

    // =========================================================================
    // Catalog Lookup & Pinning
    // =========================================================================

    /// Probes local tier presence (`Published` and `Sealing`) for `key` under `TenantId::DEFAULT`.
    pub fn locate(&self, arena: ArenaId, key: ObjectKey) -> BlockPresence {
        self.locate_for_tenant(TenantId::DEFAULT, arena, key)
    }

    /// Probes local tier presence (`Published` and `Sealing`) for `(tenant, arena, key)`.
    pub fn locate_for_tenant(
        &self,
        tenant: TenantId,
        arena: ArenaId,
        key: ObjectKey,
    ) -> BlockPresence {
        let mut presence = BlockPresence::default();
        let Ok(sk) = self.scoped_key(tenant, arena, key) else {
            return presence;
        };
        if let Some(gate) = self.gate.as_ref() {
            for (tid, _) in gate.locate(sk) {
                if let Some(&(a, kind)) = self.tier_to_caller.get(&tid.0)
                    && a == arena
                {
                    presence.published = presence.published.insert(kind);
                }
            }
        }
        for tier in [TierKind::Gpu, TierKind::Dram, TierKind::Nvme] {
            let tuple = Self::key_tuple(tenant, arena, tier, key);
            let sealing_hw = self
                .in_flight_seals
                .get(&tuple)
                .is_some_and(|s| !s.unlink_on_publish);
            let sealing_virt = self
                .virtual_seals
                .get(&tuple)
                .is_some_and(|s| !s.unlink_on_publish);
            if sealing_hw || sealing_virt {
                presence.sealing = presence.sealing.insert(tier);
            }
        }
        presence
    }

    /// Batch metadata-only local tier probe for `TenantId::DEFAULT`.
    pub fn locate_batch(&self, arena: ArenaId, keys: &[ObjectKey], out: &mut Vec<BlockPresence>) {
        self.locate_batch_for_tenant(TenantId::DEFAULT, arena, keys, out);
    }

    /// Batch metadata-only local tier probe for `tenant`.
    pub fn locate_batch_for_tenant(
        &self,
        tenant: TenantId,
        arena: ArenaId,
        keys: &[ObjectKey],
        out: &mut Vec<BlockPresence>,
    ) {
        out.clear();
        out.reserve(keys.len());
        for &key in keys {
            out.push(self.locate_for_tenant(tenant, arena, key));
        }
    }

    /// Pins a live (`Published` or `Sealing`) block on `(arena, tier)` for `TenantId::DEFAULT`.
    pub fn pin(
        &mut self,
        arena: ArenaId,
        key: ObjectKey,
        tier: TierKind,
    ) -> Result<Option<BlockRef>, CacheError> {
        self.pin_for_tenant(TenantId::DEFAULT, arena, key, tier)
    }

    /// Pins a live (`Published` or `Sealing`) block on `(arena, tier)` for `tenant`.
    pub fn pin_for_tenant(
        &mut self,
        tenant: TenantId,
        arena: ArenaId,
        key: ObjectKey,
        tier: TierKind,
    ) -> Result<Option<BlockRef>, CacheError> {
        self.drain_drop_inbox();
        let (ka, tid) = self.resolve_tier(arena, tier)?;
        let sk = ScopedKey::new(tenant, ka, key);
        match self.gate_mut()?.pin(sk, tid) {
            Ok(pin) => {
                self.policy.on_touch(tenant, arena, tier, key);
                return Ok(Some(BlockRef::new(
                    pin,
                    arena,
                    tier,
                    key,
                    tenant,
                    self.state_view.clone(),
                    None,
                    Arc::clone(&self.drop_inbox),
                )));
            }
            Err(DriverError::NotFound) => {}
            Err(e) => return Err(map_driver_err(e, "pin")),
        }

        let tuple = Self::key_tuple(tenant, arena, tier, key);
        if let Some(iseal) = self.in_flight_seals.get(&tuple)
            && !iseal.unlink_on_publish
        {
            return Ok(Some(iseal.block.clone()));
        }
        if let Some(vseal) = self.virtual_seals.get(&tuple)
            && !vseal.unlink_on_publish
            && let Some(inner) = vseal.weak_ref.upgrade()
        {
            return Ok(Some(BlockRef::from_inner(inner)));
        }
        Ok(None)
    }

    // =========================================================================
    // Single-Hop Tier Copy, Scratch Copy & Non-Blocking Multi-Hop StageDag
    // =========================================================================

    /// Single-hop verified copy of `key` from `src_tier` to `dst_tier` for `TenantId::DEFAULT`.
    pub fn copy_to_tier_async(
        &mut self,
        arena: ArenaId,
        key: ObjectKey,
        src_tier: TierKind,
        dst_tier: TierKind,
        opts: &TransferOpts,
    ) -> Result<CopyOutcome, CacheError> {
        self.copy_to_tier_internal(
            TenantId::DEFAULT,
            arena,
            key,
            src_tier,
            dst_tier,
            opts,
            false,
        )
    }

    /// Single-hop verified copy of `key` from `src_tier` to `dst_tier` for `tenant`.
    pub fn copy_to_tier_for_tenant_async(
        &mut self,
        tenant: TenantId,
        arena: ArenaId,
        key: ObjectKey,
        src_tier: TierKind,
        dst_tier: TierKind,
        opts: &TransferOpts,
    ) -> Result<CopyOutcome, CacheError> {
        self.copy_to_tier_internal(tenant, arena, key, src_tier, dst_tier, opts, false)
    }

    #[allow(clippy::too_many_arguments)]
    fn copy_to_tier_internal(
        &mut self,
        tenant: TenantId,
        arena: ArenaId,
        key: ObjectKey,
        src_tier: TierKind,
        dst_tier: TierKind,
        opts: &TransferOpts,
        cold_band: bool,
    ) -> Result<CopyOutcome, CacheError> {
        self.drain_drop_inbox();
        let (ka, src_tid) = self.resolve_tier(arena, src_tier)?;
        let (_, dst_tid) = self.resolve_tier(arena, dst_tier)?;
        let sk = ScopedKey::new(tenant, ka, key);
        let dst_tuple = Self::key_tuple(tenant, arena, dst_tier, key);

        // Deduplicate onto existing Published or Sealing replica on `dst_tier`.
        if let Some(existing) = self.pin_for_tenant(tenant, arena, key, dst_tier)? {
            return Ok(CopyOutcome {
                ready_fence: existing.ready_fence(),
                block: existing,
                deduplicated: true,
            });
        }

        // Enforce destination hard quota before allocating a destination frame.
        let dst_usage = self.tenant_usage(tenant, arena, dst_tier);
        self.policy
            .check_hard_quota(tenant, arena, dst_tier, dst_usage)?;

        // Pin source replica (`Published` required by `copy_slot_async`).
        let src_pin = match self.gate_mut()?.pin(sk, src_tid) {
            Ok(p) => p,
            Err(DriverError::NotFound) => {
                return Err(CacheError::NotFound {
                    detail: format!(
                        "source key not published on arena {} tier {src_tier:?}",
                        arena.0
                    ),
                });
            }
            Err(e) => return Err(map_driver_err(e, "copy_to_tier source pin")),
        };

        // Allocate destination `MutTicket` (reclaiming retired blocks on first `Busy`).
        let dst_mut = match self.gate_mut()?.alloc_mut(ka, dst_tid, tenant) {
            Ok(tk) => tk,
            Err(DriverError::Busy) => {
                let _ = self.reclaim_inner(arena, dst_tier, 64);
                match self.gate_mut()?.alloc_mut(ka, dst_tid, tenant) {
                    Ok(tk) => tk,
                    Err(e) => {
                        if let Some(g) = self.gate.as_mut() {
                            let _ = g.release_pin(src_pin);
                        }
                        return Err(match e {
                            DriverError::Busy => CacheError::TierFull {
                                arena,
                                tier: dst_tier,
                            },
                            other => map_driver_err(other, "copy_to_tier dst alloc"),
                        });
                    }
                }
            }
            Err(e) => {
                if let Some(g) = self.gate.as_mut() {
                    let _ = g.release_pin(src_pin);
                }
                return Err(map_driver_err(e, "copy_to_tier dst alloc"));
            }
        };

        let needs_cuda = matches!(src_tier, TierKind::Gpu) || matches!(dst_tier, TierKind::Gpu);
        let stream_opt = if needs_cuda {
            match opts.stream {
                Some(s) if !Self::is_virtual_stream(s) => Some(s),
                _ => self.internal_stream,
            }
        } else {
            None
        };

        let dst_slot = dst_mut.slot();
        let copy_res =
            self.gate_mut()?
                .copy_slot_async(&src_pin, dst_mut, sk, opts.sub_range, stream_opt);
        if let Some(g) = self.gate.as_mut() {
            let _ = g.release_pin(src_pin);
        }

        let (dst_pin, fid_opt) = copy_res.map_err(|e| map_driver_err(e, "copy_slot_async"))?;
        let ready_fence = fid_opt.map(|fid| EventFence::new(fid, Arc::clone(&self.drop_inbox)));
        let bref = BlockRef::new(
            dst_pin,
            arena,
            dst_tier,
            key,
            tenant,
            self.state_view.clone(),
            ready_fence.clone(),
            Arc::clone(&self.drop_inbox),
        );

        if bref.is_published() {
            self.policy
                .on_insert(tenant, arena, dst_tier, key, cold_band);
        } else {
            self.in_flight_seals.insert(
                dst_tuple,
                InFlightSeal {
                    block: bref.clone(),
                    unlink_on_publish: false,
                    cold_band,
                },
            );
            self.slot_to_in_flight.insert(dst_slot.0, dst_tuple);
        }

        Ok(CopyOutcome {
            block: bref,
            deduplicated: false,
            ready_fence,
        })
    }

    /// Lightweight `Mutable -> Mutable` scratch copy with zero catalog churn (used for speculative rollback).
    pub fn copy_mut_to_mut_async(
        &mut self,
        src: &MutBlock,
        dst: &MutBlock,
        stream: Option<StreamId>,
    ) -> Result<Option<EventFence>, CacheError> {
        let src_tk = src.ticket().ok_or_else(|| CacheError::InvalidArgument {
            detail: "source MutBlock ticket already consumed".to_owned(),
        })?;
        let dst_tk = dst.ticket().ok_or_else(|| CacheError::InvalidArgument {
            detail: "destination MutBlock ticket already consumed".to_owned(),
        })?;
        let needs_cuda = matches!(src.tier(), TierKind::Gpu) || matches!(dst.tier(), TierKind::Gpu);
        let stream_opt = if needs_cuda {
            match stream {
                Some(s) if !Self::is_virtual_stream(s) => Some(s),
                _ => self.internal_stream,
            }
        } else {
            None
        };
        let fid_opt = self
            .gate_mut()?
            .copy_mut_to_mut_async(src_tk, dst_tk, stream_opt)
            .map_err(|e| map_driver_err(e, "copy_mut_to_mut_async"))?;
        Ok(fid_opt.map(|fid| EventFence::new(fid, Arc::clone(&self.drop_inbox))))
    }

    /// Starts a non-blocking multi-hop promotion of `key` to `target_tier` for `TenantId::DEFAULT`.
    pub fn stage_to_tier_async(
        &mut self,
        arena: ArenaId,
        key: ObjectKey,
        target_tier: TierKind,
        opts: &TransferOpts,
    ) -> StageHandle {
        self.stage_to_tier_for_tenant_async(TenantId::DEFAULT, arena, key, target_tier, opts, None)
    }

    /// Starts a non-blocking multi-hop promotion (0-hop, 1-hop, or 2-hop `Nvme->Dram->Gpu` /
    /// `Peer->Dram->Gpu`) driven strictly by [`Self::poll`] with zero spinning.
    pub fn stage_to_tier_for_tenant_async(
        &mut self,
        tenant: TenantId,
        arena: ArenaId,
        key: ObjectKey,
        target_tier: TierKind,
        opts: &TransferOpts,
        remote_grant: Option<GrantCapFrame>,
    ) -> StageHandle {
        let spec = StageSpec {
            tenant,
            arena,
            key,
            target_tier,
            opts: *opts,
            remote_grant,
        };
        let phase = self.advance_queued_stage(&spec);
        self.stages.insert(spec, phase)
    }

    /// Queries the current status of a [`StageHandle`], consuming it once `Ready` or `Failed`.
    pub fn poll_stage(&mut self, handle: StageHandle) -> StageStatus {
        self.stages.poll_status(handle)
    }

    /// Cancels an in-flight [`StageHandle`], releasing pinned staging blocks and unlinking
    /// any transient DRAM frame cleanly.
    pub fn cancel_stage(&mut self, handle: StageHandle) {
        if let Some((tenant, arena, key)) = self.stages.cancel(handle) {
            self.drain_drop_inbox();
            let _ = self.evict_for_tenant(tenant, arena, key, TierKind::Dram, EvictMode::Unlink);
        } else {
            self.drain_drop_inbox();
        }
    }

    fn can_wait_for_tier_capacity(&self, arena: ArenaId, tier: TierKind) -> bool {
        if self.has_reclaimable_in_flight(arena, tier) {
            return true;
        }
        if self
            .pending_demotions
            .iter()
            .any(|d| d.arena == arena && d.src_tier == tier)
        {
            return true;
        }
        if tier == TierKind::Dram && self.stages.has_transient_dram_in_flight(arena) {
            return true;
        }
        let tc: u8 = match tier {
            TierKind::Gpu => 0,
            TierKind::Dram => 1,
            TierKind::Nvme => 2,
        };
        if self
            .in_flight_seals
            .iter()
            .any(|(&(_, a, t, _), s)| a == arena.0 && t == tc && s.unlink_on_publish)
        {
            return true;
        }
        if let (Ok((ka, tid)), Some(gate)) = (self.resolve_tier(arena, tier), self.gate.as_ref())
            && let Ok(slots) = gate.snapshot_resident(ka, tid)
            && slots
                .iter()
                .any(|rs| rs.state == SlotState::Draining && !rs.pinned)
        {
            return true;
        }
        false
    }

    fn advance_queued_stage(&mut self, spec: &StageSpec) -> StagePhase {
        let presence = self.locate_for_tenant(spec.tenant, spec.arena, spec.key);

        // 0-hop: already live (`Published` or `Sealing`) on target tier.
        if presence.has_live_on(spec.target_tier) {
            match self.pin_for_tenant(spec.tenant, spec.arena, spec.key, spec.target_tier) {
                Ok(Some(block)) => {
                    return StagePhase::Ready {
                        block,
                        origin_tier: spec.target_tier,
                    };
                }
                Ok(None) => {}
                Err(err) => return StagePhase::Failed(err),
            }
        }

        // 1-hop `Dram -> Gpu` (never auto-evicts hot GPU tier; policy controls GPU eviction).
        if spec.target_tier == TierKind::Gpu && presence.has_published_on(TierKind::Dram) {
            return match self.copy_to_tier_internal(
                spec.tenant,
                spec.arena,
                spec.key,
                TierKind::Dram,
                TierKind::Gpu,
                &spec.opts,
                false,
            ) {
                Ok(out) => StagePhase::Ready {
                    block: out.block,
                    origin_tier: TierKind::Dram,
                },
                Err(CacheError::TierFull { .. })
                    if self.can_wait_for_tier_capacity(spec.arena, TierKind::Gpu) =>
                {
                    StagePhase::Queued
                }
                Err(err) => StagePhase::Failed(err),
            };
        }

        // 1-hop `Nvme -> Dram` or 2-hop `Nvme -> Dram -> Gpu`.
        if presence.has_published_on(TierKind::Nvme) {
            if self
                .tier_stats(spec.arena, TierKind::Dram)
                .is_some_and(|s| s.free_blocks == 0)
            {
                let _ = self.ensure_capacity(spec.arena, TierKind::Dram, 1);
            }
            return match self.copy_to_tier_internal(
                spec.tenant,
                spec.arena,
                spec.key,
                TierKind::Nvme,
                TierKind::Dram,
                &TransferOpts::new(),
                false,
            ) {
                Ok(out) => {
                    let transient = !out.deduplicated && spec.target_tier == TierKind::Gpu;
                    if out.block.is_published() {
                        if spec.target_tier == TierKind::Dram {
                            StagePhase::Ready {
                                block: out.block,
                                origin_tier: TierKind::Nvme,
                            }
                        } else {
                            self.launch_stage_hop2(spec, out.block, transient, TierKind::Nvme)
                        }
                    } else {
                        StagePhase::Hop1InFlight {
                            dram_block: out.block,
                            transient_dram: transient,
                            origin_tier: TierKind::Nvme,
                            pull_handle: None,
                        }
                    }
                }
                Err(CacheError::TierFull { .. })
                    if self.can_wait_for_tier_capacity(spec.arena, TierKind::Dram) =>
                {
                    StagePhase::Queued
                }
                Err(err) => StagePhase::Failed(err),
            };
        }

        // Remote RDMA pull (1-hop GDR directly to target tier, or 2-hop `Peer -> Dram -> Gpu`).
        if let (Some(peer), Some(grant)) = (spec.opts.remote_peer, spec.remote_grant) {
            let direct_dst = if spec.target_tier == TierKind::Gpu {
                // Attempt direct GDR to GPU first; fall back to DRAM staging when GPU MR is unavailable.
                match self.pull_slice_from_peer_async(
                    peer,
                    grant,
                    spec.arena,
                    TierKind::Gpu,
                    spec.key,
                    0,
                    spec.tenant,
                ) {
                    Ok((ph, bref)) => {
                        return StagePhase::Hop1InFlight {
                            dram_block: bref,
                            transient_dram: false,
                            origin_tier: TierKind::Gpu,
                            pull_handle: Some(ph),
                        };
                    }
                    Err(CacheError::Driver { .. } | CacheError::FeatureDisabled { .. }) => {
                        TierKind::Dram
                    }
                    Err(CacheError::TierFull { .. })
                        if self.can_wait_for_tier_capacity(spec.arena, TierKind::Gpu) =>
                    {
                        return StagePhase::Queued;
                    }
                    Err(err) => return StagePhase::Failed(err),
                }
            } else {
                TierKind::Dram
            };
            if direct_dst == TierKind::Dram
                && self
                    .tier_stats(spec.arena, TierKind::Dram)
                    .is_some_and(|s| s.free_blocks == 0)
            {
                let _ = self.ensure_capacity(spec.arena, TierKind::Dram, 1);
            }
            return match self.pull_slice_from_peer_async(
                peer,
                grant,
                spec.arena,
                direct_dst,
                spec.key,
                0,
                spec.tenant,
            ) {
                Ok((ph, bref)) => StagePhase::Hop1InFlight {
                    dram_block: bref,
                    transient_dram: spec.target_tier == TierKind::Gpu,
                    origin_tier: TierKind::Dram,
                    pull_handle: Some(ph),
                },
                Err(CacheError::TierFull { .. })
                    if self.can_wait_for_tier_capacity(spec.arena, TierKind::Dram) =>
                {
                    StagePhase::Queued
                }
                Err(err) => StagePhase::Failed(err),
            };
        }

        StagePhase::Failed(CacheError::NotFound {
            detail: format!("key not found in any tier for arena {}", spec.arena.0),
        })
    }

    fn launch_stage_hop2(
        &mut self,
        spec: &StageSpec,
        dram_block: BlockRef,
        transient_dram: bool,
        origin_tier: TierKind,
    ) -> StagePhase {
        match self.copy_to_tier_internal(
            spec.tenant,
            spec.arena,
            spec.key,
            TierKind::Dram,
            TierKind::Gpu,
            &spec.opts,
            false,
        ) {
            Ok(gpu_out) => {
                drop(dram_block);
                if transient_dram {
                    self.drain_drop_inbox();
                    let _ = self.evict_for_tenant(
                        spec.tenant,
                        spec.arena,
                        spec.key,
                        TierKind::Dram,
                        EvictMode::Unlink,
                    );
                }
                StagePhase::Ready {
                    block: gpu_out.block,
                    origin_tier,
                }
            }
            Err(CacheError::TierFull { .. })
                if self.can_wait_for_tier_capacity(spec.arena, TierKind::Gpu) =>
            {
                StagePhase::Hop1ReadyWaitingTarget {
                    dram_block,
                    transient_dram,
                    origin_tier,
                }
            }
            Err(err) => {
                drop(dram_block);
                if transient_dram {
                    self.drain_drop_inbox();
                    let _ = self.evict_for_tenant(
                        spec.tenant,
                        spec.arena,
                        spec.key,
                        TierKind::Dram,
                        EvictMode::IfUnpinned,
                    );
                }
                StagePhase::Failed(err)
            }
        }
    }

    fn advance_all_stages(&mut self) -> usize {
        let ids = self.stages.ids();
        let mut advanced = 0usize;
        for id in ids {
            let Some(mut task) = self.stages.take_task(id) else {
                continue;
            };
            let next_phase = match task.phase {
                StagePhase::Queued => {
                    let p = self.advance_queued_stage(&task.spec);
                    if !matches!(p, StagePhase::Queued) {
                        advanced += 1;
                    }
                    p
                }
                StagePhase::Hop1InFlight {
                    dram_block,
                    transient_dram,
                    origin_tier,
                    pull_handle,
                } => {
                    if let Some(ph) = pull_handle {
                        match self.poll_pull(ph) {
                            Some(Ok(pulled)) => {
                                advanced += 1;
                                if pulled.tier() == task.spec.target_tier {
                                    StagePhase::Ready {
                                        block: pulled,
                                        origin_tier,
                                    }
                                } else {
                                    self.launch_stage_hop2(
                                        &task.spec,
                                        pulled,
                                        transient_dram,
                                        origin_tier,
                                    )
                                }
                            }
                            Some(Err(err)) => {
                                advanced += 1;
                                drop(dram_block);
                                StagePhase::Failed(err)
                            }
                            None => StagePhase::Hop1InFlight {
                                dram_block,
                                transient_dram,
                                origin_tier,
                                pull_handle: Some(ph),
                            },
                        }
                    } else if dram_block.is_published() {
                        advanced += 1;
                        if task.spec.target_tier == TierKind::Dram {
                            StagePhase::Ready {
                                block: dram_block,
                                origin_tier,
                            }
                        } else {
                            self.launch_stage_hop2(
                                &task.spec,
                                dram_block,
                                transient_dram,
                                origin_tier,
                            )
                        }
                    } else if StageDag::is_hop1_failed(&dram_block) {
                        advanced += 1;
                        drop(dram_block);
                        StagePhase::Failed(CacheError::Driver {
                            detail: format!(
                                "async Hop-1 staging failed for arena {}",
                                task.spec.arena.0
                            ),
                        })
                    } else {
                        StagePhase::Hop1InFlight {
                            dram_block,
                            transient_dram,
                            origin_tier,
                            pull_handle: None,
                        }
                    }
                }
                StagePhase::Hop1ReadyWaitingTarget {
                    dram_block,
                    transient_dram,
                    origin_tier,
                } => {
                    let p =
                        self.launch_stage_hop2(&task.spec, dram_block, transient_dram, origin_tier);
                    if !matches!(p, StagePhase::Hop1ReadyWaitingTarget { .. }) {
                        advanced += 1;
                    }
                    p
                }
                done @ (StagePhase::Ready { .. } | StagePhase::Failed(_)) => done,
            };
            task.phase = next_phase;
            self.stages.put_task(id, task);
        }
        advanced
    }

    // =========================================================================
    // Immutable `ReadOnlySlab` Registration & Host Row Gather
    // =========================================================================

    /// Registers an immutable fixed-row `ReadOnlySlab` backed by Host DRAM or NVMe `O_DIRECT`.
    pub fn register_ro_slab(&mut self, cfg: RoSlabConfig) -> Result<SlabId, CacheError> {
        let total = cfg
            .num_rows
            .checked_mul(cfg.row_bytes)
            .filter(|&b| b > 0)
            .ok_or_else(|| CacheError::InvalidArgument {
                detail: "RoSlabConfig num_rows * row_bytes overflowed or was zero".to_owned(),
            })?;
        match cfg.backing {
            RoSlabBacking::HostOwned(bytes) => {
                if (bytes.len() as u64) != total {
                    return Err(CacheError::InvalidArgument {
                        detail: format!(
                            "HostOwned ReadOnlySlab length {} != num_rows * row_bytes ({total})",
                            bytes.len()
                        ),
                    });
                }
                let slab = HostSlab::alloc(bytes.len())
                    .map_err(|e| map_driver_err(e, "HostSlab::alloc(ro_slab)"))?;
                slab.write_slice(0, &bytes)
                    .map_err(|e| map_driver_err(e, "HostSlab::write_slice(ro_slab)"))?;
                self.gate_mut()?
                    .register_ro_slab_host(cfg.num_rows, cfg.row_bytes, slab)
                    .map_err(|e| map_driver_err(e, "register_ro_slab_host"))
            }
            RoSlabBacking::HostExternal(ext) => {
                let slab = HostSlab::from_external(ext);
                self.gate_mut()?
                    .register_ro_slab_host(cfg.num_rows, cfg.row_bytes, slab)
                    .map_err(|e| map_driver_err(e, "register_ro_slab_host(external)"))
            }
            RoSlabBacking::NvmePath { path, base_offset } => {
                let path_str = path.to_str().ok_or_else(|| CacheError::InvalidArgument {
                    detail: "NVMe ReadOnlySlab path must be valid UTF-8".to_owned(),
                })?;
                let file = open_path_direct(path_str, base_offset, total, true, false)
                    .map_err(|e| map_driver_err(e, "open_path_direct(ro_slab)"))?;
                self.gate_mut()?
                    .register_ro_slab_nvme(cfg.num_rows, cfg.row_bytes, file)
                    .map_err(|e| map_driver_err(e, "register_ro_slab_nvme"))
            }
        }
    }

    /// Gathers `row_ids` from a registered `ReadOnlySlab` into a writable Host DRAM [`MutBlock`].
    ///
    /// Returns `Ok(None)` when completed synchronously (Host DRAM slab) or `Ok(Some(gather_id))`
    /// when submitted asynchronously over NVMe `io_uring` (poll via [`Self::poll`] + [`Self::poll_ro_gather`]).
    pub fn gather_ro_rows_to_host(
        &mut self,
        slab: SlabId,
        row_ids: &[u32],
        dst_host: &MutBlock,
    ) -> Result<Option<u64>, CacheError> {
        let tk = dst_host
            .ticket()
            .ok_or_else(|| CacheError::InvalidArgument {
                detail: "destination MutBlock ticket already consumed".to_owned(),
            })?;
        let gid_opt = self
            .gate_mut()?
            .gather_ro_slab_to_host(slab, row_ids, tk)
            .map_err(|e| map_driver_err(e, "gather_ro_slab_to_host"))?;
        if let Some(gid) = gid_opt {
            self.pending_ro_gathers.insert(gid, None);
        }
        Ok(gid_opt)
    }

    /// Polls completion of an asynchronous NVMe `ReadOnlySlab` gather.
    pub fn poll_ro_gather(&mut self, gather_id: u64) -> Option<Result<usize, CacheError>> {
        let ready = self
            .pending_ro_gathers
            .get(&gather_id)
            .is_some_and(Option::is_some);
        if ready {
            self.pending_ro_gathers.remove(&gather_id).flatten()
        } else {
            None
        }
    }

    /// Returns the base [`HostAddr`] of a host-backed `ReadOnlySlab` for GPU UVA gather kernels.
    pub fn ro_slab_host_addr(&self, slab: SlabId) -> Result<HostAddr, CacheError> {
        self.gate()?
            .ro_slab_host_addr(slab)
            .map_err(|e| map_driver_err(e, "ro_slab_host_addr"))
    }

    // =========================================================================
    // RDMA Cross-Node P/D Control & Zero-Copy Pulls
    // =========================================================================

    /// Returns the local RDMA HCA endpoint frame when RDMA was enabled at [`Self::open`].
    pub fn local_rdma_endpoint(&self) -> Option<QpEndpointFrame> {
        self.local_rdma_endpoint
    }

    /// Registers a remote RDMA peer's non-blocking TCP control channel and optional RC QP endpoint.
    pub fn add_peer(
        &mut self,
        endpoint: PeerEndpoint,
        tcp_channel: TcpChannel,
    ) -> Result<Option<QpEndpointFrame>, CacheError> {
        self.gate_mut()?
            .add_rdma_peer(endpoint.peer_id.0, tcp_channel, endpoint.qp_endpoint)
            .map_err(|e| map_driver_err(e, "add_rdma_peer"))
    }

    /// Completes the 2-sided RC QP handshake (`INIT -> RTR -> RTS`) for a previously added peer.
    pub fn connect_peer(&mut self, endpoint: PeerEndpoint) -> Result<(), CacheError> {
        let Some(remote_ep) = endpoint.qp_endpoint else {
            return Err(CacheError::InvalidArgument {
                detail: "connect_peer requires a concrete QpEndpointFrame".to_owned(),
            });
        };
        self.gate_mut()?
            .connect_rdma_peer(endpoint.peer_id.0, remote_ep)
            .map_err(|e| map_driver_err(e, "connect_rdma_peer"))
    }

    /// Binds a Type-2B RDMA memory window covering `sub_range` of a pinned block for `peer`,
    /// returning its unique `grant_tag`. Once bound, `poll()` automatically delivers the
    /// `GrantCapFrame` over the peer's TCP control channel.
    pub fn grant_remote_read(
        &mut self,
        peer: PeerId,
        block: &BlockRef,
        sub_range: SubRange,
    ) -> Result<u64, CacheError> {
        let gate = self.gate_mut()?;
        block.with_ticket(|pin_opt| {
            let pin = pin_opt.ok_or_else(|| CacheError::Busy {
                detail: "cannot grant remote read on virtually sealing block".to_owned(),
            })?;
            gate.grant_remote_read(peer.0, pin, sub_range)
                .map_err(|e| map_driver_err(e, "grant_remote_read"))
        })
    }

    /// Initiates unilateral IBTA fenced `LOCAL_INV` revocation of `grant_tag`.
    pub fn revoke_remote_grant(&mut self, grant_tag: u64) -> Result<(), CacheError> {
        self.gate_mut()?
            .revoke_remote_grant_unilateral(grant_tag)
            .map_err(|e| map_driver_err(e, "revoke_remote_grant_unilateral"))
    }

    /// Sends a verified `CapWireFrame` over a peer's TCP control channel.
    pub fn send_rdma_control(
        &mut self,
        peer: PeerId,
        frame: &CapWireFrame,
    ) -> Result<bool, CacheError> {
        self.gate_mut()?
            .send_rdma_control(peer.0, frame)
            .map_err(|e| map_driver_err(e, "send_rdma_control"))
    }

    /// Drains inbound `GrantCapFrame`s received from peers during [`Self::poll`].
    pub fn take_inbound_grants(&mut self) -> Vec<GrantCapFrame> {
        std::mem::take(&mut self.inbound_grants)
            .into_values()
            .collect()
    }

    /// Peeks an inbound `GrantCapFrame` by `grant_tag`.
    pub fn inbound_grant(&self, grant_tag: u64) -> Option<GrantCapFrame> {
        self.inbound_grants.get(&grant_tag).copied()
    }

    /// Drains inbound `RevokeFenceFrame`s received from peers during [`Self::poll`].
    pub fn take_inbound_revokes(&mut self) -> Vec<RevokeFenceFrame> {
        std::mem::take(&mut self.inbound_revokes)
    }

    /// Drains grant tags whose local Type-2B MW bind CQE completed during [`Self::poll`].
    pub fn take_completed_rdma_binds(&mut self) -> Vec<u64> {
        std::mem::take(&mut self.completed_rdma_binds)
    }

    /// Drains grant tags whose local IBTA `LOCAL_INV` revocation CQE completed during [`Self::poll`].
    pub fn take_completed_rdma_revokes(&mut self) -> Vec<u64> {
        std::mem::take(&mut self.completed_rdma_revokes)
    }

    /// Posts an asynchronous RDMA READ pull of `grant_frame` from `peer` into a freshly allocated
    /// `(dst_arena, dst_tier)` frame at `dst_offset`, publishing under `(tenant, dst_arena, dst_key)`.
    #[allow(clippy::too_many_arguments)]
    pub fn pull_slice_from_peer_async(
        &mut self,
        peer: PeerId,
        grant_frame: GrantCapFrame,
        dst_arena: ArenaId,
        dst_tier: TierKind,
        dst_key: ObjectKey,
        dst_offset: u64,
        tenant: TenantId,
    ) -> Result<(PullHandle, BlockRef), CacheError> {
        self.drain_drop_inbox();
        let (ka, dst_tid) = self.resolve_tier(dst_arena, dst_tier)?;
        let usage = self.tenant_usage(tenant, dst_arena, dst_tier);
        self.policy
            .check_hard_quota(tenant, dst_arena, dst_tier, usage)?;

        let dst_mut = match self.gate_mut()?.alloc_mut(ka, dst_tid, tenant) {
            Ok(tk) => tk,
            Err(DriverError::Busy) => {
                let _ = self.reclaim_inner(dst_arena, dst_tier, 64);
                self.gate_mut()?
                    .alloc_mut(ka, dst_tid, tenant)
                    .map_err(|e| match e {
                        DriverError::Busy => CacheError::TierFull {
                            arena: dst_arena,
                            tier: dst_tier,
                        },
                        other => map_driver_err(other, "pull_slice_from_peer dst alloc"),
                    })?
            }
            Err(e) => return Err(map_driver_err(e, "pull_slice_from_peer dst alloc")),
        };

        let sk = ScopedKey::new(tenant, ka, dst_key);
        let dst_slot = dst_mut.slot();
        let (cookie_id, pin) = self
            .gate_mut()?
            .pull_remote_slice_async(peer.0, grant_frame, dst_mut, sk, dst_offset)
            .map_err(|e| map_driver_err(e, "pull_remote_slice_async"))?;

        let bref = BlockRef::new(
            pin,
            dst_arena,
            dst_tier,
            dst_key,
            tenant,
            self.state_view.clone(),
            None,
            Arc::clone(&self.drop_inbox),
        );
        let tuple = Self::key_tuple(tenant, dst_arena, dst_tier, dst_key);
        self.in_flight_seals.insert(
            tuple,
            InFlightSeal {
                block: bref.clone(),
                unlink_on_publish: false,
                cold_band: false,
            },
        );
        self.slot_to_in_flight.insert(dst_slot.0, tuple);
        self.pending_pulls
            .insert(cookie_id, PullState::Pending(bref.clone()));
        Ok((PullHandle(cookie_id), bref))
    }

    /// Queries completion of an asynchronous RDMA peer pull.
    pub fn poll_pull(&mut self, handle: PullHandle) -> Option<Result<BlockRef, CacheError>> {
        let terminal = matches!(
            self.pending_pulls.get(&handle.0),
            Some(PullState::Ready(_) | PullState::Failed(_))
        );
        if terminal {
            match self.pending_pulls.remove(&handle.0) {
                Some(PullState::Ready(bref)) => Some(Ok(bref)),
                Some(PullState::Failed(err)) => Some(Err(err)),
                _ => None,
            }
        } else {
            None
        }
    }

    // =========================================================================
    // Eviction, Cascading Capacity Control & Reclamation
    // =========================================================================

    /// Evicts `(arena, key, tier)` for `TenantId::DEFAULT`.
    pub fn evict(
        &mut self,
        arena: ArenaId,
        key: ObjectKey,
        tier: TierKind,
        mode: EvictMode,
    ) -> Result<(), CacheError> {
        self.evict_for_tenant(TenantId::DEFAULT, arena, key, tier, mode)
    }

    /// Evicts `(tenant, arena, key, tier)` under `EvictMode::IfUnpinned` or `EvictMode::Unlink`.
    pub fn evict_for_tenant(
        &mut self,
        tenant: TenantId,
        arena: ArenaId,
        key: ObjectKey,
        tier: TierKind,
        mode: EvictMode,
    ) -> Result<(), CacheError> {
        self.drain_drop_inbox();
        let (ka, tid) = self.resolve_tier(arena, tier)?;
        let sk = ScopedKey::new(tenant, ka, key);
        let tuple = Self::key_tuple(tenant, arena, tier, key);

        if let Some(vseal) = self.virtual_seals.get_mut(&tuple) {
            if mode == EvictMode::IfUnpinned && vseal.weak_ref.strong_count() > 0 {
                return Err(CacheError::Pinned {
                    detail: "cannot evict pinned virtually sealing block".to_owned(),
                });
            }
            vseal.unlink_on_publish = true;
            return Ok(());
        }
        if let Some(iseal) = self.in_flight_seals.get_mut(&tuple) {
            if mode == EvictMode::IfUnpinned && iseal.block.strong_count() > 1 {
                return Err(CacheError::Pinned {
                    detail: "cannot evict pinned sealing block".to_owned(),
                });
            }
            iseal.unlink_on_publish = true;
            return Ok(());
        }

        let unlink = matches!(mode, EvictMode::Unlink);
        match self.gate_mut()?.evict(sk, tid, unlink) {
            Ok(_) => {
                self.policy.on_remove(tenant, arena, tier, key);
                Ok(())
            }
            Err(DriverError::Busy) => Err(CacheError::Pinned {
                detail: format!(
                    "block is pinned or holds active remote grant on arena {} tier {tier:?}",
                    arena.0
                ),
            }),
            Err(e) => Err(map_driver_err(e, "evict")),
        }
    }

    /// Reclaims up to `max_blocks` unpinned, fence-retired `Draining` blocks on `(arena, tier)`.
    pub fn reclaim(&mut self, arena: ArenaId, tier: TierKind, max_blocks: usize) -> usize {
        self.drain_drop_inbox();
        self.reclaim_inner(arena, tier, max_blocks)
    }

    /// Non-blocking single-step capacity preparation ensuring at least `needed` free blocks on
    /// `(arena, tier)` via reclamation, deterministic 2-band LRU cascading demotion, and eviction.
    pub fn ensure_capacity(
        &mut self,
        arena: ArenaId,
        tier: TierKind,
        needed: usize,
    ) -> Result<(), CacheError> {
        if needed == 0 {
            return Ok(());
        }
        self.drain_drop_inbox();
        let _ = self.reclaim_inner(arena, tier, needed.max(64));
        let Some(stats) = self.tier_stats(arena, tier) else {
            return Err(CacheError::NotFound {
                detail: format!("tier {tier:?} not configured on arena {}", arena.0),
            });
        };
        if (stats.free_blocks as usize) >= needed {
            return Ok(());
        }

        let deficit = needed.saturating_sub(stats.free_blocks as usize);
        let occ = self.collect_tier_occupancy(arena, tier);
        let victims = self.policy.select_victims(
            arena,
            tier,
            None,
            &occ.usages,
            deficit.saturating_mul(4).max(16),
        );
        let downstream = self.policy.downstream_tier(tier).filter(|&dt| {
            self.arenas
                .get(&arena)
                .is_some_and(|e| e.tier_id(dt).is_some())
        });

        for (v_tenant, v_key) in victims {
            let cur_free = self
                .tier_stats(arena, tier)
                .map_or(0, |s| s.free_blocks as usize);
            if cur_free >= needed {
                return Ok(());
            }
            let active_demotions = self
                .pending_demotions
                .iter()
                .filter(|d| d.arena == arena && d.src_tier == tier)
                .count();
            if cur_free.saturating_add(active_demotions) >= needed {
                break;
            }
            if occ.pinned.contains(&(v_tenant.0, v_key.0)) {
                continue;
            }
            let src_tuple = Self::key_tuple(v_tenant, arena, tier, v_key);
            if self.demoting_keys.contains(&src_tuple) {
                continue;
            }
            if let Some(dst_tier) = downstream {
                let already_down = self
                    .locate_for_tenant(v_tenant, arena, v_key)
                    .has_live_on(dst_tier);
                if !already_down {
                    // Best-effort non-blocking capacity on downstream tier first.
                    let _ = self.ensure_capacity(arena, dst_tier, 1);
                    match self.copy_to_tier_internal(
                        v_tenant,
                        arena,
                        v_key,
                        tier,
                        dst_tier,
                        &TransferOpts::new(),
                        true,
                    ) {
                        Ok(out) => {
                            if out.block.is_published() {
                                drop(out.block);
                                self.drain_drop_inbox();
                                if self
                                    .evict_for_tenant(
                                        v_tenant,
                                        arena,
                                        v_key,
                                        tier,
                                        EvictMode::IfUnpinned,
                                    )
                                    .is_ok()
                                {
                                    let _ = self.reclaim_inner(arena, tier, deficit.max(64));
                                }
                            } else {
                                self.demoting_keys.insert(src_tuple);
                                self.pending_demotions.push(PendingDemotion {
                                    tenant: v_tenant,
                                    arena,
                                    src_tier: tier,
                                    dst_tier,
                                    key: v_key,
                                    dst_block: out.block,
                                });
                            }
                            continue;
                        }
                        Err(CacheError::TierFull { .. } | CacheError::QuotaExceeded { .. }) => {
                            if self.can_wait_for_tier_capacity(arena, dst_tier) {
                                continue;
                            }
                        }
                        Err(_) => continue,
                    }
                }
            }
            if self
                .evict_for_tenant(v_tenant, arena, v_key, tier, EvictMode::IfUnpinned)
                .is_ok()
            {
                let _ = self.reclaim_inner(arena, tier, deficit.max(64));
            }
        }

        let after_free = self
            .tier_stats(arena, tier)
            .map_or(0, |s| s.free_blocks as usize);
        if after_free >= needed {
            Ok(())
        } else {
            Err(CacheError::TierFull { arena, tier })
        }
    }

    /// Evicts up to `max_blocks` coldest unpinned blocks on `(arena, tier)` without cascading
    /// and reclaims retired slots immediately, returning the number evicted.
    pub fn evict_cold(&mut self, arena: ArenaId, tier: TierKind, max_blocks: usize) -> usize {
        if max_blocks == 0 {
            let _ = self.reclaim(arena, tier, 64);
            return 0;
        }
        self.drain_drop_inbox();
        let usages = self.collect_tenant_usages(arena, tier);
        let victims =
            self.policy
                .select_victims(arena, tier, None, &usages, max_blocks.saturating_mul(2));
        let mut evicted = 0usize;
        for (v_tenant, v_key) in victims {
            if evicted >= max_blocks {
                break;
            }
            if self
                .evict_for_tenant(v_tenant, arena, v_key, tier, EvictMode::IfUnpinned)
                .is_ok()
            {
                evicted += 1;
            }
        }
        let _ = self.reclaim_inner(arena, tier, max_blocks.max(64));
        evicted
    }

    /// Evicts up to `max_blocks` unpinned blocks belonging to `tenant` on `(arena, tier)` and reclaims.
    pub fn evict_tenant(
        &mut self,
        tenant: TenantId,
        arena: ArenaId,
        tier: TierKind,
        max_blocks: usize,
    ) -> usize {
        if max_blocks == 0 {
            let _ = self.reclaim(arena, tier, 64);
            return 0;
        }
        self.drain_drop_inbox();
        let usages = self.collect_tenant_usages(arena, tier);
        let victims = self.policy.select_victims(
            arena,
            tier,
            Some(tenant),
            &usages,
            max_blocks.saturating_mul(2),
        );
        let mut evicted = 0usize;
        for (v_tenant, v_key) in victims {
            if evicted >= max_blocks {
                break;
            }
            if self
                .evict_for_tenant(v_tenant, arena, v_key, tier, EvictMode::IfUnpinned)
                .is_ok()
            {
                evicted += 1;
            }
        }
        let _ = self.reclaim_inner(arena, tier, max_blocks.max(64));
        evicted
    }

    // =========================================================================
    // Non-Blocking Poll Loop
    // =========================================================================

    /// Advances all hardware completions (CUDA events, `io_uring` CQEs, RDMA CQEs, TCP control),
    /// drains `DropInbox`, retires virtual CPU streams, completes pending cascading demotions,
    /// advances `StageDag`, and reclaims retired slots.
    pub fn poll(&mut self) -> Result<PollReport, CacheError> {
        self.drain_drop_inbox();
        let mut report = PollReport::default();

        // 1. Advance pure-CPU virtual streams, virtual seals, and virtual quarantine.
        for vs in &mut self.virtual_streams {
            vs.confirmed_seq = vs.next_seq.saturating_sub(1);
        }
        let ready_vkeys: Vec<KeyTuple> = self
            .virtual_seals
            .iter()
            .filter_map(|(&k, v)| self.is_virtual_seq_retired(v.timeline, v.seq).then_some(k))
            .collect();
        for k in ready_vkeys {
            if let Some(vseal) = self.virtual_seals.remove(&k)
                && let Ok((ka, tid)) = self.resolve_tier(vseal.arena, vseal.tier)
            {
                let sk = ScopedKey::new(vseal.tenant, ka, vseal.key);
                let seal_res = self.gate_mut()?.seal_mut(vseal.mut_ticket, sk, None);
                match seal_res {
                    Ok((pin, _)) => {
                        report.blocks_published += 1;
                        vseal.vstate.store(STATE_PUBLISHED, Ordering::Release);
                        if let Some(inner) = vseal.weak_ref.upgrade() {
                            if let Some(extra) = BlockRef::attach_pin_ticket(&inner, pin)
                                && let Some(g) = self.gate.as_mut()
                            {
                                let _ = g.release_pin(extra);
                            }
                        } else if let Some(g) = self.gate.as_mut() {
                            let _ = g.release_pin(pin);
                        }
                        if vseal.unlink_on_publish {
                            if let Some(g) = self.gate.as_mut() {
                                let _ = g.evict(sk, tid, true);
                            }
                        } else {
                            self.policy.on_insert(
                                vseal.tenant,
                                vseal.arena,
                                vseal.tier,
                                vseal.key,
                                vseal.cold_band,
                            );
                        }
                    }
                    Err(_) => {
                        report.blocks_failed += 1;
                    }
                }
            }
        }

        let old_quar = std::mem::take(&mut self.virtual_quarantine);
        for entry in old_quar {
            if self.is_virtual_seq_retired(entry.timeline, entry.seq) {
                self.free_mut_ticket_inner(entry.ticket, None);
                report.blocks_reclaimed += self.reclaim_inner(entry.arena, entry.tier, 64);
            } else {
                self.virtual_quarantine.push(entry);
            }
        }

        // 2. Poll verified `DriverGate` (CUDA, NVMe `io_uring`, RDMA CQ + TCP control).
        let drv = self
            .gate_mut()?
            .poll()
            .map_err(|e| map_driver_err(e, "DriverGate::poll"))?;

        report.blocks_published += drv.published_slots.len();
        report.blocks_failed += drv.failed_slots.len();
        report.gpu_fences_completed += drv.retired_fences.len();
        report.nvme_cqes += drv.completed_gathers.len();
        report.rdma_binds_completed += drv.completed_rdma_binds.len();
        report.rdma_revokes_completed += drv.completed_rdma_revokes.len();
        report.rdma_pulls_completed += drv.completed_rdma_pulls.len();
        report.inbound_grants += drv.inbound_grants.len();
        report.inbound_revokes += drv.inbound_revokes.len();

        // Update auto-released sync fences and confirmed GPU sequence watermarks.
        for fid in drv.retired_fences {
            if let Some(sync_opt) = self
                .auto_release_fences
                .remove(&(fid.index, fid.generation))
            {
                if let Some((tl, seq)) = sync_opt {
                    let cur = self.gpu_confirmed_seq.entry(tl).or_insert(0);
                    if seq > *cur {
                        *cur = seq;
                    }
                }
                if let Some(g) = self.gate.as_mut() {
                    let _ = g.release_fence(fid);
                }
            }
        }

        // Complete published hardware seals and release `in_flight_seals` internal pins.
        let mut deferred_unlinks: Vec<(TenantId, ArenaId, TierKind, ObjectKey)> = Vec::new();
        for (slot, _) in drv.published_slots {
            if let Some(tuple) = self.slot_to_in_flight.remove(&slot.0)
                && let Some(iseal) = self.in_flight_seals.remove(&tuple)
            {
                let tenant = TenantId(tuple.0);
                let arena = ArenaId(tuple.1);
                let tier = match tuple.2 {
                    0 => TierKind::Gpu,
                    1 => TierKind::Dram,
                    _ => TierKind::Nvme,
                };
                let key = ObjectKey(tuple.3);
                drop(iseal.block);
                if iseal.unlink_on_publish {
                    deferred_unlinks.push((tenant, arena, tier, key));
                } else {
                    self.policy
                        .on_insert(tenant, arena, tier, key, iseal.cold_band);
                }
            }
        }
        for slot in drv.failed_slots {
            if let Some(tuple) = self.slot_to_in_flight.remove(&slot.0) {
                let _ = self.in_flight_seals.remove(&tuple);
            }
        }

        // Drain DropInbox so internal pins dropped from `in_flight_seals` release before eviction/reclaim.
        self.drain_drop_inbox();
        for (tenant, arena, tier, key) in deferred_unlinks {
            let _ = self.evict_for_tenant(tenant, arena, key, tier, EvictMode::Unlink);
        }

        // Record NVMe `ReadOnlySlab` gather completions.
        for (gid, res) in drv.completed_gathers {
            let mapped = res.map_err(|e| map_driver_err(e, "nvme ro_slab gather"));
            self.pending_ro_gathers.insert(gid, Some(mapped));
        }

        // Record RDMA binds, revokes, pulls, and inbound wire frames.
        self.completed_rdma_binds.extend(drv.completed_rdma_binds);
        self.completed_rdma_revokes
            .extend(drv.completed_rdma_revokes);
        for g in drv.inbound_grants {
            self.inbound_grants.insert(g.grant_tag, g);
        }
        self.inbound_revokes.extend(drv.inbound_revokes);
        for (cookie_id, res) in drv.completed_rdma_pulls {
            if let Some(PullState::Pending(bref)) = self.pending_pulls.remove(&cookie_id) {
                match res {
                    Ok(_) => {
                        self.pending_pulls.insert(cookie_id, PullState::Ready(bref));
                    }
                    Err(e) => {
                        drop(bref);
                        self.pending_pulls
                            .insert(cookie_id, PullState::Failed(map_driver_err(e, "rdma pull")));
                    }
                }
            }
        }

        // 3. Complete cascading demotions whose downstream replica has now published.
        let old_demotions = std::mem::take(&mut self.pending_demotions);
        for dem in old_demotions {
            let src_tuple = Self::key_tuple(dem.tenant, dem.arena, dem.src_tier, dem.key);
            if dem.dst_block.is_published() {
                drop(dem.dst_block);
                self.demoting_keys.remove(&src_tuple);
                self.drain_drop_inbox();
                let _ = self.evict_for_tenant(
                    dem.tenant,
                    dem.arena,
                    dem.key,
                    dem.src_tier,
                    EvictMode::IfUnpinned,
                );
            } else if StageDag::is_hop1_failed(&dem.dst_block) {
                drop(dem.dst_block);
                self.demoting_keys.remove(&src_tuple);
            } else {
                self.pending_demotions.push(dem);
            }
        }

        // 3b. Reclaim retired `Draining` blocks before advancing `StageDag` so newly freed DRAM/GPU
        //     frames are immediately available to queued multi-hop stages on the same poll tick.
        self.drain_drop_inbox();
        let arena_ids: Vec<ArenaId> = self.arenas.keys().copied().collect();
        for &arena in &arena_ids {
            for tier in [TierKind::Gpu, TierKind::Dram, TierKind::Nvme] {
                report.blocks_reclaimed += self.reclaim_inner(arena, tier, 64);
            }
        }

        // 4. Advance non-blocking `StageDag` tasks.
        report.stages_advanced = self.advance_all_stages();

        // 5. Reclaim any blocks unlinked or retired during Step 4.
        self.drain_drop_inbox();
        for arena in arena_ids {
            for tier in [TierKind::Gpu, TierKind::Dram, TierKind::Nvme] {
                report.blocks_reclaimed += self.reclaim_inner(arena, tier, 64);
            }
        }

        Ok(report)
    }

    // =========================================================================
    // Inspection & Diagnostics
    // =========================================================================

    /// Returns capacity and occupancy statistics for `(arena, tier)`, if configured.
    pub fn tier_stats(&self, arena: ArenaId, tier: TierKind) -> Option<TierStats> {
        let entry = self.arenas.get(&arena)?;
        let tid = entry.tier_id(tier)?;
        let gate = self.gate.as_ref()?;
        let raw = gate.tier_stats(entry.kernel_arena, tid).ok()?;

        let mut v_sealing = 0u32;
        for vseal in self.virtual_seals.values() {
            if vseal.arena == arena && vseal.tier == tier {
                v_sealing = v_sealing.saturating_add(1);
            }
        }
        let mut v_quar = 0u32;
        for q in &self.virtual_quarantine {
            if q.arena == arena && q.tier == tier {
                v_quar = v_quar.saturating_add(1);
            }
        }
        let inbox_free = self.drop_inbox.pending_free_mut_count(arena, tier);
        let mutable_adjust = entry
            .reserved_prefix_blocks
            .saturating_add(v_sealing)
            .saturating_add(v_quar)
            .saturating_add(inbox_free);

        Some(TierStats {
            block_size: entry.block_size,
            total_blocks: raw.total_slots,
            reserved_prefix_blocks: entry.reserved_prefix_blocks,
            free_blocks: raw.empty_slots,
            mutable_blocks: raw.mutable_slots.saturating_sub(mutable_adjust),
            sealing_blocks: raw.sealing_slots.saturating_add(v_sealing),
            published_blocks: raw.published_slots,
            draining_blocks: raw
                .draining_slots
                .saturating_add(v_quar)
                .saturating_add(inbox_free),
        })
    }

    /// Populates `out` with a deterministic snapshot of resident entries on `(arena, tier)`.
    pub fn snapshot_resident(&self, arena: ArenaId, tier: TierKind, out: &mut Vec<ResidentEntry>) {
        out.clear();
        let Some(entry) = self.arenas.get(&arena) else {
            return;
        };
        let Some((tid, first_slot)) = entry.tier_info(tier) else {
            return;
        };
        let Some(gate) = self.gate.as_ref() else {
            return;
        };
        let Ok(slots) = gate.snapshot_resident(entry.kernel_arena, tid) else {
            return;
        };
        for rs in slots {
            if rs.state == SlotState::Published || rs.state == SlotState::Sealing {
                out.push(ResidentEntry {
                    tenant: rs.key.tenant,
                    arena,
                    tier,
                    key: rs.key.key,
                    slot_index: rs.slot.0.saturating_sub(first_slot),
                    state: BlockState::from_kernel(rs.state),
                    version: rs.version,
                });
            }
        }
    }

    /// Returns `true` if `(arena, tier)` has in-flight writes, pending demotions, or fence-guarded
    /// draining slots that [`Self::poll`] can make forward progress on.
    pub fn has_reclaimable_in_flight(&self, arena: ArenaId, tier: TierKind) -> bool {
        let Ok((ka, tid)) = self.resolve_tier(arena, tier) else {
            return false;
        };
        let Some(gate) = self.gate.as_ref() else {
            return false;
        };
        if gate.has_reclaimable_in_flight(ka, tid).unwrap_or(false) {
            return true;
        }
        if self.drop_inbox.pending_free_mut_count(arena, tier) > 0 {
            return true;
        }
        if self
            .virtual_quarantine
            .iter()
            .any(|q| q.arena == arena && q.tier == tier)
        {
            return true;
        }
        if self
            .virtual_seals
            .values()
            .any(|v| v.arena == arena && v.tier == tier)
        {
            return true;
        }
        if self
            .in_flight_seals
            .keys()
            .any(|&(_, a, tc, _)| a == arena.0 && tc == tier_code(tier))
        {
            return true;
        }
        if self
            .pending_demotions
            .iter()
            .any(|d| d.arena == arena && (d.src_tier == tier || d.dst_tier == tier))
        {
            return true;
        }
        if !self.auto_release_fences.is_empty()
            && self
                .tier_stats(arena, tier)
                .is_some_and(|s| s.draining_blocks > 0)
        {
            return true;
        }
        false
    }

    /// Convenience mask of all local tiers currently configured on `arena`.
    pub fn configured_tiers(&self, arena: ArenaId) -> TierMask {
        let Some(entry) = self.arenas.get(&arena) else {
            return TierMask::EMPTY;
        };
        let mut mask = TierMask::EMPTY;
        if entry.gpu_tier.is_some() {
            mask = mask.insert(TierKind::Gpu);
        }
        if entry.dram_tier.is_some() {
            mask = mask.insert(TierKind::Dram);
        }
        if entry.nvme_tier.is_some() {
            mask = mask.insert(TierKind::Nvme);
        }
        mask
    }
}
