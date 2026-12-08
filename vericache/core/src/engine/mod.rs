#![cfg_attr(verus_only, verifier::loop_isolation(false))]
#[cfg(verus_only)]
use crate::backends::device::{
    core_tier_append, device_put_binding_versions, device_puts_untouched,
};
use crate::backends::device::{DefaultDeviceBackend, DeviceEvent};
use crate::backends::host::HostBackend;
#[cfg(verus_only)]
use crate::backends::host::{
    lemma_core_tier_append_preserves_host, lemma_core_transition_preserves_host,
};
#[cfg(feature = "nvme")]
use crate::backends::nvme::{NvmeBackend, NvmeProgress};
#[cfg(all(feature = "rdma", verus_only))]
use crate::backends::rdma::peer::PeerSession;
#[cfg(all(feature = "rdma", verus_only))]
use crate::backends::rdma::{
    lemma_foreign_shares_trans, lemma_peer_core_step_trans_retire_new_init,
    lemma_peer_leases_disjoint_sym, lemma_peer_step_footprint_with_pins,
    lemma_peer_step_preserves_sibling_session, peer_core_step, peer_foreign_shares_preserved,
    peer_step_with_pins,
};
#[cfg(verus_only)]
use crate::backends::{alloc_fresh_for_core, source_fresh_for_ledger};
use crate::backends::{
    BackendResult, DeviceAttachment, DeviceBackend, DeviceLease, DevicePollReport, HostSlabBackend,
};
#[cfg(verus_only)]
use crate::frame::*;
use crate::kernel::*;
use crate::spec::*;
#[cfg(feature = "nvme")]
use crate::timeline::BITMAP_CAPACITY;
#[cfg(verus_only)]
use crate::timeline::*;
use transfer::context::*;
#[cfg(feature = "rdma")]
use transfer::domain::TransferEvent;
#[cfg(verus_only)]
use transfer::domain::{EventSource, NodeId};
use transfer::host::{ExternalHostSlab, HostSlice};
#[cfg(feature = "nvme")]
use transfer::nvme::DIRECT_IO_ALIGNMENT;
use transfer::transport::ByteTransport;
#[cfg(verus_only)]
use transfer_core::memory::RdmaRegisterableSlab;
#[cfg(verus_only)]
use vericache_kernel::compose::*;
use vericache_kernel::spi::*;
use vstd::prelude::*;

mod boundary;
use boundary::{is_caller_device_timeline, matches_backends};
mod caller;
pub mod external_write;
#[cfg(feature = "rdma")]
mod fetch;
mod gpu_routes;
mod inspect;
pub mod mutable;
#[cfg(any(test, verus_only))]
mod no_device_tests;
mod nvme_storage;
mod peer_storage;
#[cfg(feature = "rdma")]
mod peers;
mod routes;

#[cfg(feature = "cuda")]
pub use crate::backends::CudaAttachment;
pub use external_write::{
    ExternalWritePoll, GpuWriteReservation, HostWriteReservation, PendingExternalDeviceWrite,
    SealOutcome,
};
pub use mutable::MutAlloc;
#[cfg(verus_only)]
pub use nvme_storage::nvme_same_config;
pub use nvme_storage::NvmeStorage;
use nvme_storage::{empty_nvme_storage, nvme_tier};
#[cfg(all(feature = "nvme", verus_only))]
use nvme_storage::{
    lemma_nvme_poll_untouched_siblings, nvme_pair_disjoint, nvme_pairwise_disjoint,
};
#[cfg(verus_only)]
use nvme_storage::{
    lemma_preserve_nvme, lemma_preserve_nvme_tier_append, nvme_compatible, nvme_tier_spec,
    nvme_untouched, nvme_well_formed,
};
use peer_storage::empty_peer_storage;
#[cfg(all(feature = "nvme", verus_only))]
use peer_storage::lemma_peer_pulls_untouched_by_nvme_poll;
#[cfg(all(feature = "rdma", verus_only))]
use peer_storage::nvme_peer_pulls_disjoint;
pub use peer_storage::PeerStorage;
#[cfg(verus_only)]
use peer_storage::{
    lemma_peer_pulls_untouched_not_checked_out_sealing, lemma_preserve_peer_storage,
    lemma_preserve_peer_storage_tier_append, peer_storage_untouched, peer_storage_well_formed,
};
#[cfg(all(feature = "rdma", verus_only))]
use peer_storage::{peer_session_compatible, peers_pairwise_disjoint};
#[cfg(feature = "rdma")]
pub use peers::{DistributedEvent, PendingReadGrant};

verus! {

pub const LOCAL_SLOT_GPU: u8 = 0;

pub const LOCAL_SLOT_DRAM: u8 = 1;

pub const LOCAL_SLOT_NVME: u8 = 2;

/// Zero-cost placeholder transport for local-only `CacheEngine` instances.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct NoTransport;

impl ByteTransport for NoTransport {
    type Error = ();

    fn send_frame(&mut self, _frame: &[u8]) -> Result<(), Self::Error> {
        Err(())
    }

    fn recv_frame(&mut self) -> Result<Vec<u8>, Self::Error> {
        Err(())
    }

    fn try_recv_frame(&mut self) -> Result<Option<Vec<u8>>, Self::Error> {
        Err(())
    }
}

/// Active local Host-DRAM read lease (`'static`), allowing concurrent zero-copy
/// reads without borrowing `CacheEngine`.
pub struct HostLease {
    pub handle: ReadLeaseHandle,
    pub version: VersionId,
    pub arena: ArenaId,
    pub slot_index: u32,
    pub host_addr: usize,
    pub frame_size: usize,
    pub slice: HostSlice<'static>,
    pub cap: Tracked<ShareCap>,
}

pub type GpuLease = DeviceLease;

/// Publication deduplication policy when freezing a mutable block.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum SealMode {
    #[default]
    InsertIfAbsent,
    Replace,
}

/// Registered per-arena metadata tracked inside `CacheEngine`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArenaMeta {
    pub id: ArenaId,
    pub block_size: usize,
    pub reserved_prefix_blocks: u32,
    pub gpu_tier: Option<TierId>,
    pub dram_tier: Option<TierId>,
    pub nvme_tier: Option<TierId>,
}

/// Local residency snapshot returned by `CacheEngine::probe(arena, key)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArenaProbe {
    pub arena: ArenaId,
    pub gpu: Option<(FrameId, u8, VersionId)>,
    pub dram: Option<(FrameId, u8, VersionId)>,
    pub nvme: Option<(FrameId, u8, VersionId)>,
    pub published_version: Option<VersionId>,
}

/// Host DRAM arena backing choice for `CacheEngine::add_arena`.
pub enum HostArenaBacking {
    Owned { num_frames: u32, align: usize },
    External { slab: ExternalHostSlab, num_frames: u32 },
}

/// NVMe arena configuration for `CacheEngine::add_arena`.
#[cfg(feature = "nvme")]
pub struct NvmeArenaSpec<'p> {
    pub path: &'p str,
    pub base_offset: u64,
    pub num_frames: u32,
    pub ring_entries: u32,
    pub create_if_missing: bool,
}

pub open(crate) spec fn hosts_well_formed(
    hosts: Seq<HostBackend>,
    host_ctx: &SyncContext,
    core: &CacheCore,
) -> bool {
    &&& forall|h: int|
        0 <= h < hosts.len() ==> {
            &&& (#[trigger] hosts[h]).well_formed(core)
            &&& host_ctx.source@.source() != hosts[h].ctx.source@.source()
        }
    &&& forall|h1: int, h2: int|
        0 <= h1 < h2 < hosts.len() ==> {
            &&& (#[trigger] hosts[h1]).tier_spec() != (#[trigger] hosts[h2]).tier_spec()
            &&& hosts[h1].arena_spec() != hosts[h2].arena_spec()
            &&& hosts[h1].timeline_spec() != hosts[h2].timeline_spec()
            &&& hosts[h1].ctx.source@.source() != hosts[h2].ctx.source@.source()
        }
}

pub open(crate) spec fn devices_well_formed<D: DeviceBackend>(
    devices: Seq<D>,
    hosts: Seq<HostBackend>,
    bindings: Map<VersionId, VersionBinding>,
    core: &CacheCore,
) -> bool {
    &&& forall|d: int|
        0 <= d < devices.len() ==> {
            let dev = #[trigger] devices[d];
            &&& dev.well_formed(core)
            &&& !dev.event_source_spec().is_host()
            &&& !dev.event_source_spec().is_io_uring()
            &&& !dev.event_source_spec().is_rdma_qp()
            &&& (core.has_version_registry() ==> dev.pending_put_bindings_covered(bindings))
            &&& (forall|h: int|
                0 <= h < hosts.len() ==> dev.timeline_id_spec() != (
                #[trigger] hosts[h]).timeline_spec())
            &&& (dev.pinned_host_layout_spec() matches Some((ht, hf, hn)) ==> exists|h: int|
                0 <= h < hosts.len() && (#[trigger] hosts[h]).tier_spec() == ht
                    && hosts[h].arena_spec() == dev.device_arena_spec()
                    && hosts[h].first_frame_spec() == hf && hosts[h].num_frames_spec() == hn)
        }
    &&& forall|d1: int, d2: int|
        0 <= d1 < d2 < devices.len() ==> {
            &&& (#[trigger] devices[d1]).device_tier_spec() != (
            #[trigger] devices[d2]).device_tier_spec()
            &&& devices[d1].device_arena_spec() != devices[d2].device_arena_spec()
            &&& devices[d1].timeline_id_spec() != devices[d2].timeline_id_spec()
            &&& devices[d1].event_source_spec() != devices[d2].event_source_spec()
            &&& crate::backends::device::device_put_binding_versions(
                devices[d1].pending_puts_spec(),
            ).disjoint(
                crate::backends::device::device_put_binding_versions(
                    devices[d2].pending_puts_spec(),
                ),
            )
        }
}

pub open(crate) spec fn arenas_well_formed<D: DeviceBackend>(
    arenas: Seq<ArenaMeta>,
    core: &CacheCore,
    hosts: Seq<HostBackend>,
    devices: Seq<D>,
    nvme: &NvmeStorage,
) -> bool {
    &&& forall|i: int, j: int|
        0 <= i < j < arenas.len() ==> (#[trigger] arenas[i]).id != (#[trigger] arenas[j]).id
    &&& forall|i: int|
        0 <= i < arenas.len() ==> {
            let a = #[trigger] arenas[i];
            &&& a.block_size > 0
            &&& (a.gpu_tier matches Some(t) ==> exists|d: int|
                0 <= d < devices.len() && (#[trigger] devices[d]).device_tier_spec() == t
                    && devices[d].device_arena_spec() == a.id && core.frames_spec().tier_frame_size(
                    t,
                ) == a.block_size)
            &&& (a.dram_tier matches Some(t) ==> exists|h: int|
                0 <= h < hosts.len() && (#[trigger] hosts[h]).tier_spec() == t
                    && hosts[h].arena_spec() == a.id && core.frames_spec().tier_frame_size(t)
                    == a.block_size)
            &&& (a.nvme_tier matches Some(t) ==> {
                #[cfg(feature = "nvme")]
                let ok = exists|n: int|
                    0 <= n < nvme@.len() && (#[trigger] nvme@[n]).tier_spec() == t
                        && nvme@[n].arena_spec() == a.id && core.frames_spec().tier_frame_size(t)
                        == a.block_size;
                #[cfg(not(feature = "nvme"))]
                let ok = false;
                ok
            })
        }
}

/// Verified composable multi-arena 4-tier cache engine (`'static + Send`),
/// unifying local Host/CUDA/NVMe storage with optional `#[cfg(feature = "rdma")]`
/// distributed `PeerSession<T>` instances.
pub struct CacheEngine<T: ByteTransport = NoTransport, D: DeviceBackend = DefaultDeviceBackend> {
    pub(crate) core: CacheCore,
    pub(crate) hosts: Vec<HostBackend>,
    pub(crate) host_ctx: SyncContext,
    pub(crate) devices: Vec<D>,
    pub(crate) pending_device_bindings: Tracked<Map<VersionId, VersionBinding>>,
    pub(crate) nvme: NvmeStorage,
    pub(crate) peers: PeerStorage<T>,
    pub(crate) arenas: Vec<ArenaMeta>,
    pub(crate) caller_device_streams: Vec<Option<u64>>,
}

impl<T: ByteTransport, D: DeviceBackend> CacheEngine<T, D> {
    pub open(crate) spec fn host_ctx_spec(&self) -> SyncContext {
        self.host_ctx
    }

    pub open(crate) spec fn core_spec(&self) -> CacheCore {
        self.core
    }

    pub open(crate) spec fn hosts_spec(&self) -> Vec<HostBackend> {
        self.hosts
    }

    pub open(crate) spec fn devices_spec(&self) -> Vec<D> {
        self.devices
    }

    pub open(crate) spec fn pending_device_bindings_spec(&self) -> Tracked<
        Map<VersionId, VersionBinding>,
    > {
        self.pending_device_bindings
    }

    pub open(crate) spec fn nvme_spec(&self) -> NvmeStorage {
        self.nvme
    }

    pub open(crate) spec fn peers_spec(&self) -> PeerStorage<T> {
        self.peers
    }

    pub open(crate) spec fn arenas_spec(&self) -> Vec<ArenaMeta> {
        self.arenas
    }

    /// Back-compat single-host view (first host slab when present).
    pub open(crate) spec fn host_spec(&self) -> HostBackend {
        self.hosts@[0]
    }

    /// Back-compat single-device view (first device backend when present).
    pub open(crate) spec fn device_spec(&self) -> Option<D> {
        if self.devices@.len() > 0 {
            Some(self.devices@[0])
        } else {
            None
        }
    }

    pub open(crate) spec fn well_formed(&self) -> bool {
        &&& self.core.well_formed()
        &&& (self.core.has_version_registry() ==> self.core.all_versions_bound())
        &&& ({
            #[cfg(feature = "rdma")]
            let rdma_ok = self.peers@.len() > 0 ==> self.core.has_version_registry()
                && self.core.all_versions_bound();
            #[cfg(not(feature = "rdma"))]
            let rdma_ok = true;
            rdma_ok
        })
        &&& self.host_ctx.ready(self.core.instance_id(), self.core.node())
        &&& source_fresh_for_ledger(self.host_ctx.source@, self.core.ledger_spec()@)
        &&& hosts_well_formed(self.hosts@, &self.host_ctx, &self.core)
        &&& devices_well_formed(
            self.devices@,
            self.hosts@,
            self.pending_device_bindings@,
            &self.core,
        )
        &&& nvme_compatible(&self.nvme, &self.core, self.hosts@, self.devices@)
        &&& peer_storage_well_formed(
            &self.peers,
            &self.core,
            self.hosts@,
            self.devices@,
            &self.nvme,
        )
        &&& arenas_well_formed(self.arenas@, &self.core, self.hosts@, self.devices@, &self.nvme)
    }

    /// Construct an empty `CacheEngine` ready for dynamic `add_arena` calls.
    pub fn new_empty(core: CacheCore, host_ctx: SyncContext) -> (r: BackendResult<Self>)
        requires
            core.well_formed(),
            core.has_version_registry() ==> core.all_versions_bound(),
            host_ctx.ready(core.instance_id(), core.node()),
            source_fresh_for_ledger(host_ctx.source@, core.ledger_spec()@),
        ensures
            r matches Ok(engine) ==> {
                &&& engine.well_formed()
                &&& engine.core_spec() == core
                &&& engine.hosts_spec()@.len() == 0
                &&& engine.devices_spec()@.len() == 0
                &&& engine.arenas_spec()@.len() == 0
            },
    {
        if core.runtime_id().is_none() {
            return Err(CoreError::InvalidArgument);
        }
        Ok(
            Self {
                core,
                hosts: Vec::new(),
                host_ctx,
                devices: Vec::new(),
                pending_device_bindings: Tracked(Map::tracked_empty()),
                nvme: empty_nvme_storage(),
                peers: empty_peer_storage(),
                arenas: Vec::new(),
                caller_device_streams: Vec::new(),
            },
        )
    }

    /// Assemble a local `CacheEngine` from a single host slab plus optional device
    /// and NVMe backends.
    pub fn new_local(
        core: CacheCore,
        host: HostBackend,
        host_ctx: SyncContext,
        device: Option<D>,
        nvme: NvmeStorage,
    ) -> (r: BackendResult<Self>)
        requires
            core.well_formed(),
            core.has_version_registry() ==> core.all_versions_bound(),
            host.well_formed(&core),
            host_ctx.ready(core.instance_id(), core.node()),
            source_fresh_for_ledger(host_ctx.source@, core.ledger_spec()@),
            host_ctx.source@.source() != host.ctx_spec().source@.source(),
            device matches Some(c) ==> {
                &&& c.well_formed(&core)
                &&& c.active_put_count_spec() == 0
                &&& c.timeline_id_spec() != host.timeline_spec()
                &&& c.device_arena_spec() == host.arena_spec()
                &&& c.pinned_host_layout_spec() matches Some((tier, first, count)) ==> tier
                    == host.tier_spec() && first == host.first_frame_spec() && count
                    == host.num_frames_spec()
            },
            nvme_compatible(
                &nvme,
                &core,
                seq![host],
                match device {
                    Some(c) => seq![c],
                    None => Seq::empty(),
                },
            ),
            #[cfg(feature = "nvme")]
            forall|n: int|
                0 <= n < nvme@.len() ==> (#[trigger] nvme@[n]).arena_spec() == host.arena_spec(),
        ensures
            r matches Ok(engine) ==> {
                &&& engine.well_formed()
                &&& engine.core_spec() == core
                &&& engine.hosts_spec()@ == seq![host]
                &&& engine.nvme_spec() == nvme
            },
    {
        let mut hosts = Vec::new();
        hosts.push(host);
        let mut devices = Vec::new();
        if let Some(dev) = device {
            proof {
                assert(hosts@[0] == host);
                dev.lemma_device_layout(&core);
                dev.lemma_pending_put_model();
                dev.lemma_pending_put_bindings(Map::empty());
            }
            devices.push(dev);
        }
        Self::new(core, hosts, host_ctx, devices, nvme, empty_peer_storage())
    }

    /// Assemble a multi-arena `CacheEngine` from pre-registered host, device,
    /// NVMe, and optional RDMA peer backends.
    pub fn new(
        core: CacheCore,
        hosts: Vec<HostBackend>,
        host_ctx: SyncContext,
        devices: Vec<D>,
        nvme: NvmeStorage,
        peers: PeerStorage<T>,
    ) -> (r: BackendResult<Self>)
        requires
            core.well_formed(),
            core.has_version_registry() ==> core.all_versions_bound(),
            ({
                #[cfg(feature = "rdma")]
                let rdma_ok = peers@.len() > 0 ==> core.has_version_registry()
                    && core.all_versions_bound();
                #[cfg(not(feature = "rdma"))]
                let rdma_ok = true;
                rdma_ok
            }),
            host_ctx.ready(core.instance_id(), core.node()),
            source_fresh_for_ledger(host_ctx.source@, core.ledger_spec()@),
            hosts_well_formed(hosts@, &host_ctx, &core),
            devices_well_formed(devices@, hosts@, Map::empty(), &core),
            forall|d: int|
                0 <= d < devices@.len() ==> (#[trigger] devices@[d]).active_put_count_spec() == 0,
            nvme_compatible(&nvme, &core, hosts@, devices@),
            peer_storage_well_formed(&peers, &core, hosts@, devices@, &nvme),
        ensures
            r matches Ok(engine) ==> {
                &&& engine.well_formed()
                &&& engine.core_spec() == core
                &&& engine.hosts_spec() == hosts
                &&& engine.devices_spec() == devices
                &&& engine.nvme_spec() == nvme
                &&& engine.peers_spec() == peers
            },
    {
        let tracked bindings = Map::tracked_empty();
        proof {
            assert forall|d: int| 0 <= d < devices@.len() implies (
            #[trigger] devices@[d]).pending_put_bindings_covered(bindings) by {
                devices@[d].lemma_pending_put_model();
                devices@[d].lemma_pending_put_bindings(bindings);
            }
        }
        if !matches_backends(&core, &hosts, &devices, &nvme) {
            return Err(CoreError::InvalidArgument);
        }
        let mut arenas = Vec::new();
        let mut hi: usize = 0;
        while hi < hosts.len()
            invariant
                hi <= hosts@.len(),
                core.well_formed(),
                hosts_well_formed(hosts@, &host_ctx, &core),
                arenas_well_formed(arenas@, &core, hosts@, devices@, &nvme),
                forall|a: int|
                    0 <= a < arenas@.len() ==> exists|h: int|
                        0 <= h < hi && (#[trigger] hosts@[h]).arena_spec() == (
                        #[trigger] arenas@[a]).id,
            decreases hosts@.len() - hi,
        {
            let h = &hosts[hi];
            let block_size = core.registered_tier_frame_size(h.tier_id());
            if block_size == 0 {
                return Err(CoreError::InvalidArgument);
            }
            let ghost prev_arenas = arenas@;
            arenas.push(
                ArenaMeta {
                    id: h.arena_id(),
                    block_size,
                    reserved_prefix_blocks: 0,
                    gpu_tier: None,
                    dram_tier: Some(h.tier_id()),
                    nvme_tier: None,
                },
            );
            proof {
                assert forall|a: int| 0 <= a < arenas@.len() implies {
                    let am = #[trigger] arenas@[a];
                    &&& am.block_size > 0
                    &&& (am.dram_tier matches Some(t) ==> exists|k: int|
                        0 <= k < hosts@.len() && (#[trigger] hosts@[k]).tier_spec() == t
                            && hosts@[k].arena_spec() == am.id
                            && core.frames_spec().tier_frame_size(t) == am.block_size)
                } by {
                    if a == prev_arenas.len() {
                        assert(hosts@[hi as int].tier_spec() == h.tier_spec());
                    } else {
                        assert(arenas@[a] == prev_arenas[a]);
                    }
                }
            }
            hi += 1;
        }
        let mut di: usize = 0;
        while di < devices.len()
            invariant
                di <= devices@.len(),
                core.well_formed(),
                devices_well_formed(devices@, hosts@, bindings, &core),
                arenas_well_formed(arenas@, &core, hosts@, devices@, &nvme),
            decreases devices@.len() - di,
        {
            let dev = &devices[di];
            proof {
                dev.lemma_device_layout(&core);
            }
            let arena_id = dev.device_arena_id();
            let tier = dev.device_tier_id();
            let block_size = core.registered_tier_frame_size(tier);
            Self::check_arena_vec_block_size(&arenas, arena_id, block_size)?;
            let ghost prev_arenas = arenas@;
            Self::upsert_arena_gpu_meta(&mut arenas, arena_id, block_size, 0, tier);
            proof {
                assert forall|i: int| 0 <= i < arenas@.len() implies {
                    let a = #[trigger] arenas@[i];
                    &&& a.block_size > 0
                    &&& (a.gpu_tier matches Some(t) ==> exists|d: int|
                        0 <= d < devices@.len() && (#[trigger] devices@[d]).device_tier_spec() == t
                            && devices@[d].device_arena_spec() == a.id
                            && core.frames_spec().tier_frame_size(t) == a.block_size)
                    &&& (a.dram_tier matches Some(t) ==> exists|h: int|
                        0 <= h < hosts@.len() && (#[trigger] hosts@[h]).tier_spec() == t
                            && hosts@[h].arena_spec() == a.id && core.frames_spec().tier_frame_size(
                            t,
                        ) == a.block_size)
                    &&& (a.nvme_tier matches Some(t) ==> {
                        #[cfg(feature = "nvme")]
                        let ok = exists|n: int|
                            0 <= n < nvme@.len() && (#[trigger] nvme@[n]).tier_spec() == t
                                && nvme@[n].arena_spec() == a.id
                                && core.frames_spec().tier_frame_size(t) == a.block_size;
                        #[cfg(not(feature = "nvme"))]
                        let ok = false;
                        ok
                    })
                } by {
                    if arenas@[i].id == arena_id {
                        assert(devices@[di as int].device_tier_spec() == tier);
                    }
                }
            }
            di += 1;
        }
        #[cfg(feature = "nvme")]
        {
            let mut ni: usize = 0;
            while ni < nvme.len()
                invariant
                    ni <= nvme@.len(),
                    core.well_formed(),
                    nvme_well_formed(&nvme, &core),
                    arenas_well_formed(arenas@, &core, hosts@, devices@, &nvme),
                decreases nvme@.len() - ni,
            {
                let n = &nvme[ni];
                let arena_id = n.arena_id();
                let tier = n.tier_id();
                let block_size = core.registered_tier_frame_size(tier);
                Self::check_arena_vec_block_size(&arenas, arena_id, block_size)?;
                Self::upsert_arena_nvme_meta(&mut arenas, arena_id, block_size, tier);
                proof {
                    assert forall|i: int| 0 <= i < arenas@.len() implies {
                        let a = #[trigger] arenas@[i];
                        &&& a.block_size > 0
                        &&& (a.gpu_tier matches Some(t) ==> exists|d: int|
                            0 <= d < devices@.len() && (#[trigger] devices@[d]).device_tier_spec()
                                == t && devices@[d].device_arena_spec() == a.id
                                && core.frames_spec().tier_frame_size(t) == a.block_size)
                        &&& (a.dram_tier matches Some(t) ==> exists|h: int|
                            0 <= h < hosts@.len() && (#[trigger] hosts@[h]).tier_spec() == t
                                && hosts@[h].arena_spec() == a.id
                                && core.frames_spec().tier_frame_size(t) == a.block_size)
                        &&& (a.nvme_tier matches Some(t) ==> exists|k: int|
                            0 <= k < nvme@.len() && (#[trigger] nvme@[k]).tier_spec() == t
                                && nvme@[k].arena_spec() == a.id
                                && core.frames_spec().tier_frame_size(t) == a.block_size)
                    } by {
                        if arenas@[i].id == arena_id {
                            assert(nvme@[ni as int].tier_spec() == tier);
                        }
                    }
                }
                ni += 1;
            }
        }
        let engine = Self {
            core,
            hosts,
            host_ctx,
            devices,
            pending_device_bindings: Tracked(bindings),
            nvme,
            peers,
            arenas,
            caller_device_streams: Vec::new(),
        };
        if !engine.valid_configuration() {
            return Err(CoreError::InvalidArgument);
        }
        Ok(engine)
    }

    fn check_arena_vec_block_size(arenas: &Vec<ArenaMeta>, arena: ArenaId, block_size: usize) -> (r:
        Result<(), CoreError>)
        ensures
            r.is_ok() ==> block_size > 0 && (forall|i: int|
                0 <= i < arenas@.len() && (#[trigger] arenas@[i]).id == arena
                    ==> arenas@[i].block_size == block_size),
    {
        if block_size == 0 {
            return Err(CoreError::InvalidArgument);
        }
        let mut i: usize = 0;
        while i < arenas.len()
            invariant
                i <= arenas@.len(),
                forall|k: int|
                    0 <= k < i && (#[trigger] arenas@[k]).id == arena ==> arenas@[k].block_size
                        == block_size,
            decreases arenas@.len() - i,
        {
            if arenas[i].id.0 == arena.0 && arenas[i].block_size != block_size {
                return Err(CoreError::InvalidArgument);
            }
            i += 1;
        }
        Ok(())
    }

    fn upsert_arena_gpu_meta(
        arenas: &mut Vec<ArenaMeta>,
        id: ArenaId,
        block_size: usize,
        reserved_prefix_blocks: u32,
        gpu_tier: TierId,
    )
        requires
            block_size > 0,
            forall|i: int, j: int|
                0 <= i < j < old(arenas)@.len() ==> (#[trigger] old(arenas)@[i]).id != (
                #[trigger] old(arenas)@[j]).id,
            forall|i: int|
                0 <= i < old(arenas)@.len() && (#[trigger] old(arenas)@[i]).id == id ==> old(
                    arenas,
                )@[i].block_size == block_size,
        ensures
            forall|i: int, j: int|
                0 <= i < j < final(arenas)@.len() ==> (#[trigger] final(arenas)@[i]).id != (
                #[trigger] final(arenas)@[j]).id,
            forall|i: int|
                0 <= i < final(arenas)@.len() ==> {
                    let a = #[trigger] final(arenas)@[i];
                    if a.id == id {
                        a.block_size == block_size && a.gpu_tier == Some(gpu_tier)
                            && a.reserved_prefix_blocks == reserved_prefix_blocks && ((exists|
                            k: int,
                        |
                            0 <= k < old(arenas)@.len() && (#[trigger] old(arenas)@[k]).id == id
                                && a.dram_tier == old(arenas)@[k].dram_tier && a.nvme_tier == old(
                                arenas,
                            )@[k].nvme_tier) || (a.dram_tier is None && a.nvme_tier is None))
                    } else {
                        exists|k: int|
                            0 <= k < old(arenas)@.len() && (#[trigger] old(arenas)@[k]) == a
                    }
                },
    {
        let mut i: usize = 0;
        while i < arenas.len()
            invariant
                i <= arenas@.len(),
                forall|p: int| 0 <= p < i ==> (#[trigger] arenas@[p]).id != id,
                arenas@ == old(arenas)@,
            decreases arenas@.len() - i,
        {
            if arenas[i].id.0 == id.0 {
                let mut cur = arenas[i];
                cur.reserved_prefix_blocks = reserved_prefix_blocks;
                cur.gpu_tier = Some(gpu_tier);
                arenas.set(i, cur);
                return;
            }
            i += 1;
        }
        arenas.push(
            ArenaMeta {
                id,
                block_size,
                reserved_prefix_blocks,
                gpu_tier: Some(gpu_tier),
                dram_tier: None,
                nvme_tier: None,
            },
        );
    }

    fn upsert_arena_dram_meta(
        arenas: &mut Vec<ArenaMeta>,
        id: ArenaId,
        block_size: usize,
        reserved_prefix_blocks: u32,
        dram_tier: TierId,
    )
        requires
            block_size > 0,
            forall|i: int, j: int|
                0 <= i < j < old(arenas)@.len() ==> (#[trigger] old(arenas)@[i]).id != (
                #[trigger] old(arenas)@[j]).id,
            forall|i: int|
                0 <= i < old(arenas)@.len() && (#[trigger] old(arenas)@[i]).id == id ==> old(
                    arenas,
                )@[i].block_size == block_size,
        ensures
            forall|i: int, j: int|
                0 <= i < j < final(arenas)@.len() ==> (#[trigger] final(arenas)@[i]).id != (
                #[trigger] final(arenas)@[j]).id,
            forall|i: int|
                0 <= i < final(arenas)@.len() ==> {
                    let a = #[trigger] final(arenas)@[i];
                    if a.id == id {
                        a.block_size == block_size && a.dram_tier == Some(dram_tier) && ((exists|
                            k: int,
                        |
                            0 <= k < old(arenas)@.len() && (#[trigger] old(arenas)@[k]).id == id
                                && a.gpu_tier == old(arenas)@[k].gpu_tier && a.nvme_tier == old(
                                arenas,
                            )@[k].nvme_tier) || (a.gpu_tier is None && a.nvme_tier is None))
                    } else {
                        exists|k: int|
                            0 <= k < old(arenas)@.len() && (#[trigger] old(arenas)@[k]) == a
                    }
                },
    {
        let mut i: usize = 0;
        while i < arenas.len()
            invariant
                i <= arenas@.len(),
                forall|p: int| 0 <= p < i ==> (#[trigger] arenas@[p]).id != id,
                arenas@ == old(arenas)@,
            decreases arenas@.len() - i,
        {
            if arenas[i].id.0 == id.0 {
                let mut cur = arenas[i];
                if cur.reserved_prefix_blocks == 0 {
                    cur.reserved_prefix_blocks = reserved_prefix_blocks;
                }
                cur.dram_tier = Some(dram_tier);
                arenas.set(i, cur);
                return;
            }
            i += 1;
        }
        arenas.push(
            ArenaMeta {
                id,
                block_size,
                reserved_prefix_blocks,
                gpu_tier: None,
                dram_tier: Some(dram_tier),
                nvme_tier: None,
            },
        );
    }

    #[cfg(feature = "nvme")]
    fn upsert_arena_nvme_meta(
        arenas: &mut Vec<ArenaMeta>,
        id: ArenaId,
        block_size: usize,
        nvme_tier: TierId,
    )
        requires
            block_size > 0,
            forall|i: int, j: int|
                0 <= i < j < old(arenas)@.len() ==> (#[trigger] old(arenas)@[i]).id != (
                #[trigger] old(arenas)@[j]).id,
            forall|i: int|
                0 <= i < old(arenas)@.len() && (#[trigger] old(arenas)@[i]).id == id ==> old(
                    arenas,
                )@[i].block_size == block_size,
        ensures
            forall|i: int, j: int|
                0 <= i < j < final(arenas)@.len() ==> (#[trigger] final(arenas)@[i]).id != (
                #[trigger] final(arenas)@[j]).id,
            forall|i: int|
                0 <= i < final(arenas)@.len() ==> {
                    let a = #[trigger] final(arenas)@[i];
                    if a.id == id {
                        a.block_size == block_size && a.nvme_tier == Some(nvme_tier) && ((exists|
                            k: int,
                        |
                            0 <= k < old(arenas)@.len() && (#[trigger] old(arenas)@[k]).id == id
                                && a.gpu_tier == old(arenas)@[k].gpu_tier && a.dram_tier == old(
                                arenas,
                            )@[k].dram_tier) || (a.gpu_tier is None && a.dram_tier is None))
                    } else {
                        exists|k: int|
                            0 <= k < old(arenas)@.len() && (#[trigger] old(arenas)@[k]) == a
                    }
                },
    {
        let mut i: usize = 0;
        while i < arenas.len()
            invariant
                i <= arenas@.len(),
                forall|p: int| 0 <= p < i ==> (#[trigger] arenas@[p]).id != id,
                arenas@ == old(arenas)@,
            decreases arenas@.len() - i,
        {
            if arenas[i].id.0 == id.0 {
                let mut cur = arenas[i];
                cur.nvme_tier = Some(nvme_tier);
                arenas.set(i, cur);
                return;
            }
            i += 1;
        }
        arenas.push(
            ArenaMeta {
                id,
                block_size,
                reserved_prefix_blocks: 0,
                gpu_tier: None,
                dram_tier: None,
                nvme_tier: Some(nvme_tier),
            },
        );
    }

    pub(super) proof fn lemma_preserve_siblings_tier_append(
        before: &CacheCore,
        after: &CacheCore,
        hosts: &Vec<HostBackend>,
        host_ctx: &SyncContext,
        devices: &Vec<D>,
        nvme: &NvmeStorage,
        peers: &PeerStorage<T>,
    )
        requires
            before.well_formed(),
            after.well_formed(),
            core_tier_append(before, after),
            host_ctx.ready(before.instance_id(), before.node()),
            source_fresh_for_ledger(host_ctx.source@, before.ledger_spec()@),
            hosts_well_formed(hosts@, host_ctx, before),
            forall|d: int| 0 <= d < devices@.len() ==> (#[trigger] devices@[d]).well_formed(before),
            nvme_well_formed(nvme, before),
            #[cfg(feature = "rdma")]
            forall|p: int|
                0 <= p < peers@.len() ==> (#[trigger] peers@[p]).well_formed(before),
        ensures
            host_ctx.ready(after.instance_id(), after.node()),
            source_fresh_for_ledger(host_ctx.source@, after.ledger_spec()@),
            hosts_well_formed(hosts@, host_ctx, after),
            forall|d: int| 0 <= d < devices@.len() ==> (#[trigger] devices@[d]).well_formed(after),
            nvme_well_formed(nvme, after),
            #[cfg(feature = "rdma")]
            forall|p: int|
                0 <= p < peers@.len() ==> (#[trigger] peers@[p]).well_formed(after),
    {
        hide(CacheCore::well_formed);
        assert forall|h: int| 0 <= h < hosts@.len() implies (#[trigger] hosts@[h]).well_formed(
            after,
        ) by {
            lemma_core_tier_append_preserves_host(before, after, &hosts@[h]);
        }
        assert forall|d: int| 0 <= d < devices@.len() implies (#[trigger] devices@[d]).well_formed(
            after,
        ) by {
            devices@[d].preserve_across_tier_append(before, after);
        }
        lemma_preserve_nvme_tier_append(before, after, nvme);
        lemma_preserve_peer_storage_tier_append(before, after, peers);
    }

    pub(super) proof fn lemma_version_registry_enabled_iff(core: &CacheCore)
        requires
            core.well_formed(),
        ensures
            core.version_registry_enabled() == core.has_version_registry(),
    {
        reveal(CacheCore::well_formed);
    }

    pub(super) proof fn lemma_preserve_siblings(
        before: &CacheCore,
        after: &CacheCore,
        fp: CoreFootprint,
        hosts: &Vec<HostBackend>,
        host_ctx: &SyncContext,
        devices: &Vec<D>,
        nvme: &NvmeStorage,
        peers: &PeerStorage<T>,
    )
        requires
            before.well_formed(),
            after.well_formed(),
            core_transition(before, after, fp),
            hosts_well_formed(hosts@, host_ctx, before),
            forall|h: int|
                0 <= h < hosts@.len() ==> {
                    &&& !fp.touched_timelines.contains((#[trigger] hosts@[h]).timeline_spec())
                    &&& fp.excludes_source(hosts@[h].ctx.source@.source())
                },
            host_ctx.ready(before.instance_id(), before.node()),
            source_fresh_for_ledger(host_ctx.source@, before.ledger_spec()@),
            fp.excludes_source(host_ctx.source@.source()),
            forall|d: int|
                0 <= d < devices@.len() ==> {
                    let c = #[trigger] devices@[d];
                    &&& c.well_formed(before)
                    &&& !fp.touched_timelines.contains(c.timeline_id_spec())
                    &&& fp.excludes_source(c.event_source_spec())
                    &&& device_puts_untouched(c.pending_puts_spec(), before, fp)
                },
            nvme_well_formed(nvme, before),
            nvme_untouched(nvme, before, fp),
            #[cfg(feature = "rdma")]
            forall|i: int|
                0 <= i < peers@.len() ==> (#[trigger] peers@[i]).well_formed(before),
            peer_storage_untouched(peers, before, fp),
        ensures
            hosts_well_formed(hosts@, host_ctx, after),
            host_ctx.ready(after.instance_id(), after.node()),
            source_fresh_for_ledger(host_ctx.source@, after.ledger_spec()@),
            forall|d: int| 0 <= d < devices@.len() ==> (#[trigger] devices@[d]).well_formed(after),
            nvme_well_formed(nvme, after),
            #[cfg(feature = "rdma")]
            forall|i: int|
                0 <= i < peers@.len() ==> (#[trigger] peers@[i]).well_formed(after),
            after.frames_spec().tier_frame_sizes_spec()
                == before.frames_spec().tier_frame_sizes_spec(),
            (before.has_version_registry() && before.all_versions_bound() && fp.versions
                == VersionFootprint::unchanged() && after.version_registry_spec()
                == before.version_registry_spec()) ==> after.all_versions_bound(),
    {
        hide(CacheCore::well_formed);
        assert(after.instance_id() == before.instance_id() && after.node() == before.node()
            && after.frames_spec().tier_frame_sizes_spec()
            == before.frames_spec().tier_frame_sizes_spec()) by {
            reveal(core_transition);
            reveal(FrameTable::same_layout);
        }
        assert forall|h: int| 0 <= h < hosts@.len() implies (#[trigger] hosts@[h]).well_formed(
            after,
        ) by {
            lemma_core_transition_preserves_host(before, after, fp, &hosts@[h]);
        }
        lemma_core_transition_preserves_source(before, after, fp, host_ctx.source@);
        assert forall|d: int| 0 <= d < devices@.len() implies (#[trigger] devices@[d]).well_formed(
            after,
        ) by {
            devices@[d].preserve_across_core_transition(before, after, fp);
        }
        lemma_preserve_nvme(before, after, fp, nvme);
        lemma_preserve_peer_storage(before, after, fp, peers);
        if before.has_version_registry() && before.all_versions_bound() && fp.versions
            == VersionFootprint::unchanged() && after.version_registry_spec()
            == before.version_registry_spec() {
            assert(after.all_versions_bound()) by {
                reveal(core_transition);
            }
        }
    }

    /// Preserve all sibling backends across a pure read-pin/unpin/read-ticket
    /// transition on `frame` where `before.frames_spec().frame(frame).token is Some`
    /// and all write/lifecycle fields of `frame` are preserved.
    pub(super) proof fn lemma_preserve_siblings_after_read_pin(
        before: &CacheCore,
        after: &CacheCore,
        frame: FrameId,
        hosts: &Vec<HostBackend>,
        host_ctx: &SyncContext,
        devices: &Vec<D>,
        nvme: &NvmeStorage,
        peers: &PeerStorage<T>,
    )
        requires
            before.well_formed(),
            after.well_formed(),
            frame.0 < before.frames_spec().metas_spec().len(),
            before.frames_spec().frame(frame).token is Some,
            after.frames_spec().meta(frame).state == before.frames_spec().meta(frame).state,
            after.frames_spec().meta(frame).queued() == before.frames_spec().meta(frame).queued(),
            after.frames_spec().meta(frame).reserved() == before.frames_spec().meta(
                frame,
            ).reserved(),
            after.frames_spec().meta(frame).token_checked_out() == before.frames_spec().meta(
                frame,
            ).token_checked_out(),
            after.frames_spec().meta(frame).last_write_ticket == before.frames_spec().meta(
                frame,
            ).last_write_ticket,
            after.frames_spec().frame(frame).tier == before.frames_spec().frame(frame).tier,
            after.frames_spec().frame(frame).slot == before.frames_spec().frame(frame).slot,
            after.frames_spec().frame(frame).bound_key == before.frames_spec().frame(
                frame,
            ).bound_key,
            after.frames_spec().frame(frame).bound_version == before.frames_spec().frame(
                frame,
            ).bound_version,
            after.frames_spec().frame(frame).token is Some,
            after.frames_spec().frame(frame).frontier().last_writer == before.frames_spec().frame(
                frame,
            ).frontier().last_writer,
            after.ledger_spec() == before.ledger_spec(),
            after.timelines_spec() == before.timelines_spec()
                || after.timelines_spec().only_watermarks(&before.timelines_spec()),
            after.next_version_seq_spec() == before.next_version_seq_spec(),
            after.frames_spec().same_directory(&before.frames_spec()),
            after.frames_spec().preserves_in_flight(&before.frames_spec(), Some(frame)),
            core_transition(
                before,
                after,
                CoreFootprint {
                    touched_in_flight_frames: ISet::empty().insert(frame),
                    ..CoreFootprint::preserve_all(None, None)
                },
            ),
            hosts_well_formed(hosts@, host_ctx, before),
            host_ctx.ready(before.instance_id(), before.node()),
            source_fresh_for_ledger(host_ctx.source@, before.ledger_spec()@),
            forall|d: int| 0 <= d < devices@.len() ==> (#[trigger] devices@[d]).well_formed(before),
            nvme_well_formed(nvme, before),
            #[cfg(feature = "rdma")]
            forall|i: int|
                0 <= i < peers@.len() ==> (#[trigger] peers@[i]).well_formed(before),
        ensures
            hosts_well_formed(hosts@, host_ctx, after),
            host_ctx.ready(after.instance_id(), after.node()),
            source_fresh_for_ledger(host_ctx.source@, after.ledger_spec()@),
            forall|d: int| 0 <= d < devices@.len() ==> (#[trigger] devices@[d]).well_formed(after),
            nvme_well_formed(nvme, after),
            #[cfg(feature = "rdma")]
            forall|i: int|
                0 <= i < peers@.len() ==> (#[trigger] peers@[i]).well_formed(after),
            after.frames_spec().tier_frame_sizes_spec()
                == before.frames_spec().tier_frame_sizes_spec(),
            (before.has_version_registry() && before.all_versions_bound()
                && after.version_registry_spec() == before.version_registry_spec())
                ==> after.all_versions_bound(),
    {
        hide(CacheCore::well_formed);
        let fp = CoreFootprint {
            touched_in_flight_frames: ISet::empty().insert(frame),
            ..CoreFootprint::preserve_all(None, None)
        };
        assert(after.instance_id() == before.instance_id() && after.node() == before.node()
            && after.tiers_spec() == before.tiers_spec() && after.version_seq_limit_spec()
            == before.version_seq_limit_spec() && after.frames_spec().tier_frame_sizes_spec()
            == before.frames_spec().tier_frame_sizes_spec()) by {
            reveal(core_transition);
            reveal(FrameTable::same_layout);
        }
        assert forall|h: int| 0 <= h < hosts@.len() implies (#[trigger] hosts@[h]).well_formed(
            after,
        ) by {
            lemma_core_transition_preserves_host(before, after, fp, &hosts@[h]);
        }
        lemma_core_transition_preserves_source(before, after, fp, host_ctx.source@);
        assert forall|d: int| 0 <= d < devices@.len() implies (#[trigger] devices@[d]).well_formed(
            after,
        ) by {
            devices@[d].preserve_across_read_pin_op(before, after, frame);
        }
        lemma_preserve_nvme(before, after, fp, nvme);
        lemma_peer_pulls_untouched_not_checked_out_sealing(peers, before, fp);
        lemma_preserve_peer_storage(before, after, fp, peers);
        if before.has_version_registry() && before.all_versions_bound()
            && after.version_registry_spec() == before.version_registry_spec() {
            assert(after.all_versions_bound()) by {
                reveal(FrameTable::same_directory);
                assert forall|v: VersionId| #[trigger]
                    after.frames_spec().versions_spec()@.contains_key(
                        v,
                    ) implies after.has_version_binding(v) by {
                    assert(before.frames_spec().versions_spec()@.contains_key(v));
                }
            }
        }
    }

    /// Preserve all sibling hosts, devices, NVMe backends, and RDMA peers across
    /// a `poll_completions*` / `synchronize_device*` step on `before_dev` (removed
    /// at index `di` from `old_devices`).
    pub(super) proof fn lemma_device_poll_siblings(
        old_devices: Seq<D>,
        siblings: &Vec<D>,
        before_dev: &D,
        after_dev: &D,
        di: int,
        before: &CacheCore,
        after: &CacheCore,
        hosts: &Vec<HostBackend>,
        host_ctx: &SyncContext,
        nvme: &NvmeStorage,
        peers: &PeerStorage<T>,
        before_bindings: Map<VersionId, VersionBinding>,
        after_bindings: Map<VersionId, VersionBinding>,
    )
        requires
            before.well_formed(),
            after.well_formed(),
            0 <= di < old_devices.len(),
            old_devices[di] == *before_dev,
            siblings@ == old_devices.remove(di),
            after_dev.well_formed(after),
            after_dev.same_config(before_dev),
            after.has_version_registry() == before.has_version_registry(),
            before.has_version_registry() ==> after_dev.pending_put_bindings_covered(
                after_bindings,
            ),
            forall|i: int|
                0 <= i < after_dev.pending_puts_spec().len()
                    ==> before_dev.pending_puts_spec().contains(
                    #[trigger] after_dev.pending_puts_spec()[i],
                ),
            forall|v: VersionId|
                before_bindings.contains_key(v) && !device_put_binding_versions(
                    before_dev.pending_puts_spec(),
                ).contains(v) ==> after_bindings.contains_key(v) && after_bindings[v]
                    == before_bindings[v],
            core_transition(before, after, before_dev.poll_footprint()),
            forall|f: FrameId| #[trigger]
                before_dev.poll_footprint().touched_in_flight_frames.contains(f) && f.0
                    < before.frames_spec().metas_spec().len() ==> before.frames_spec().frame(
                    f,
                ).token is Some,
            hosts_well_formed(hosts@, host_ctx, before),
            host_ctx.ready(before.instance_id(), before.node()),
            source_fresh_for_ledger(host_ctx.source@, before.ledger_spec()@),
            devices_well_formed(old_devices, hosts@, before_bindings, before),
            nvme_compatible(nvme, before, hosts@, old_devices),
            peer_storage_well_formed(peers, before, hosts@, old_devices, nvme),
        ensures
            after_dev.device_tier_spec() == before_dev.device_tier_spec(),
            after_dev.device_arena_spec() == before_dev.device_arena_spec(),
            after_dev.timeline_id_spec() == before_dev.timeline_id_spec(),
            after_dev.event_source_spec() == before_dev.event_source_spec(),
            after_dev.pinned_host_layout_spec() == before_dev.pinned_host_layout_spec(),
            after.frames_spec().tier_frame_sizes_spec()
                == before.frames_spec().tier_frame_sizes_spec(),
            hosts_well_formed(hosts@, host_ctx, after),
            host_ctx.ready(after.instance_id(), after.node()),
            source_fresh_for_ledger(host_ctx.source@, after.ledger_spec()@),
            nvme_well_formed(nvme, after),
            #[cfg(feature = "rdma")]
            forall|p: int|
                0 <= p < peers@.len() ==> (#[trigger] peers@[p]).well_formed(after),
            forall|j: int|
                0 <= j < siblings@.len() ==> {
                    let c = #[trigger] siblings@[j];
                    &&& c.well_formed(after)
                    &&& (after.has_version_registry() ==> c.pending_put_bindings_covered(
                        after_bindings,
                    ))
                    &&& device_put_binding_versions(after_dev.pending_puts_spec()).disjoint(
                        device_put_binding_versions(c.pending_puts_spec()),
                    )
                },
    {
        hide(CacheCore::well_formed);
        broadcast use vstd::iset::group_iset_lemmas;

        let fp = before_dev.poll_footprint();
        before_dev.lemma_pending_put_model();
        after_dev.lemma_same_config(before_dev);
        assert forall|j: int| 0 <= j < siblings@.len() implies {
            let c = #[trigger] siblings@[j];
            &&& c.well_formed(before)
            &&& !fp.touched_timelines.contains(c.timeline_id_spec())
            &&& fp.excludes_source(c.event_source_spec())
            &&& device_puts_untouched(c.pending_puts_spec(), before, fp)
        } by {
            let orig = if j < di {
                j
            } else {
                j + 1
            };
            assert(siblings@[j] == old_devices[orig]);
            let c = siblings@[j];
            c.lemma_pending_put_model();
            if orig < di {
                assert(old_devices[orig].timeline_id_spec() != old_devices[di].timeline_id_spec());
                assert(device_put_binding_versions(old_devices[orig].pending_puts_spec()).disjoint(
                    device_put_binding_versions(old_devices[di].pending_puts_spec()),
                ));
            } else {
                assert(old_devices[di].timeline_id_spec() != old_devices[orig].timeline_id_spec());
                assert(device_put_binding_versions(old_devices[di].pending_puts_spec()).disjoint(
                    device_put_binding_versions(old_devices[orig].pending_puts_spec()),
                ));
            }
            let cputs = c.pending_puts_spec();
            let bputs = before_dev.pending_puts_spec();
            assert forall|i: int|
                0 <= i < cputs.len() implies !fp.touched_in_flight_frames.contains(
                (#[trigger] cputs[i]).frame,
            ) by {
                c.lemma_pending_put_valid(before, i);
                if fp.touched_in_flight_frames.contains(cputs[i].frame) {
                    let k = choose|k: int|
                        0 <= k < bputs.len() && (#[trigger] bputs[k]).frame == cputs[i].frame;
                    before_dev.lemma_pending_put_valid(before, k);
                    assert(before.frames_spec().meta(cputs[i].frame).last_write_ticket.timeline_id()
                        == c.timeline_id_spec());
                    assert(before.frames_spec().meta(bputs[k].frame).last_write_ticket.timeline_id()
                        == before_dev.timeline_id_spec());
                    assert(false);
                }
            }
            assert forall|i: int| 0 <= i < cputs.len() implies match (#[trigger] cputs[i]).publish {
                Some(
                    crate::backends::device::PendingDevicePublication {
                        version,
                        only_if_current: false,
                        ..
                    },
                ) => !fp.versions.specific.unwrap().contains(version),
                _ => true,
            } by {
                if let Some(
                    crate::backends::device::PendingDevicePublication {
                        version,
                        only_if_current: false,
                        ..
                    },
                ) = cputs[i].publish {
                    assert(cputs[i].publishes_new_version(version));
                    assert(device_put_binding_versions(cputs).contains(version));
                }
            }
        }
        lemma_peer_pulls_untouched_not_checked_out_sealing(peers, before, fp);
        Self::lemma_preserve_siblings(before, after, fp, hosts, host_ctx, siblings, nvme, peers);
        assert forall|j: int| 0 <= j < siblings@.len() implies {
            let c = #[trigger] siblings@[j];
            &&& (after.has_version_registry() ==> c.pending_put_bindings_covered(after_bindings))
            &&& device_put_binding_versions(after_dev.pending_puts_spec()).disjoint(
                device_put_binding_versions(c.pending_puts_spec()),
            )
        } by {
            let orig = if j < di {
                j
            } else {
                j + 1
            };
            assert(siblings@[j] == old_devices[orig]);
            let c = siblings@[j];
            let cputs = c.pending_puts_spec();
            let bputs = before_dev.pending_puts_spec();
            let aputs = after_dev.pending_puts_spec();
            if orig < di {
                assert(device_put_binding_versions(cputs).disjoint(
                    device_put_binding_versions(bputs),
                ));
            } else {
                assert(device_put_binding_versions(bputs).disjoint(
                    device_put_binding_versions(cputs),
                ));
            }
            if after.has_version_registry() {
                c.lemma_pending_put_bindings(before_bindings);
                c.lemma_pending_put_bindings(after_bindings);
                assert forall|i: int| 0 <= i < cputs.len() implies (
                #[trigger] cputs[i]).binding_covered(after_bindings) by {
                    assert(cputs[i].binding_covered(before_bindings));
                    if let Some(
                        crate::backends::device::PendingDevicePublication {
                            version,
                            only_if_current: false,
                            ..
                        },
                    ) = cputs[i].publish {
                        assert(cputs[i].publishes_new_version(version));
                        assert(device_put_binding_versions(cputs).contains(version));
                        assert(!device_put_binding_versions(bputs).contains(version));
                    }
                }
            }
            assert forall|v: VersionId|
                device_put_binding_versions(aputs).contains(v) implies !device_put_binding_versions(
                cputs,
            ).contains(v) by {
                let k = choose|k: int|
                    0 <= k < aputs.len() && (#[trigger] aputs[k]).publishes_new_version(v);
                assert(bputs.contains(aputs[k]));
                let bk = choose|bk: int| 0 <= bk < bputs.len() && bputs[bk] == aputs[k];
                assert(bputs[bk].publishes_new_version(v));
                assert(device_put_binding_versions(bputs).contains(v));
            }
        }
    }

    /// Preserve all sibling hosts, devices, NVMe backends, and RDMA peers across
    /// an NVMe `poll_completions*` / `wait_one_completion` step on `before_nvme`
    /// (removed at index `ni` from `old_nvme`).
    #[cfg(feature = "nvme")]
    pub(super) proof fn lemma_nvme_poll_siblings(
        old_nvme: &NvmeStorage,
        siblings: &NvmeStorage,
        before_nvme: &NvmeBackend,
        after_nvme: &NvmeBackend,
        ni: int,
        before: &CacheCore,
        after: &CacheCore,
        hosts: &Vec<HostBackend>,
        host_ctx: &SyncContext,
        devices: &Vec<D>,
        peers: &PeerStorage<T>,
        bindings: Map<VersionId, VersionBinding>,
    )
        requires
            before.well_formed(),
            after.well_formed(),
            0 <= ni < old_nvme@.len(),
            old_nvme@[ni] == *before_nvme,
            siblings@ == old_nvme@.remove(ni),
            after_nvme.well_formed(after),
            after_nvme.pending_from(before_nvme),
            after_nvme.arena_spec() == before_nvme.arena_spec(),
            after_nvme.tier_spec() == before_nvme.tier_spec(),
            after_nvme.timeline_spec() == before_nvme.timeline_spec(),
            core_transition(before, after, before_nvme.poll_footprint()),
            forall|f: FrameId| #[trigger]
                before_nvme.poll_footprint().touched_in_flight_frames.contains(f)
                    ==> before.frames_spec().frame(f).token is None,
            hosts_well_formed(hosts@, host_ctx, before),
            host_ctx.ready(before.instance_id(), before.node()),
            source_fresh_for_ledger(host_ctx.source@, before.ledger_spec()@),
            devices_well_formed(devices@, hosts@, bindings, before),
            nvme_compatible(old_nvme, before, hosts@, devices@),
            peer_storage_well_formed(peers, before, hosts@, devices@, old_nvme),
        ensures
            hosts_well_formed(hosts@, host_ctx, after),
            host_ctx.ready(after.instance_id(), after.node()),
            source_fresh_for_ledger(host_ctx.source@, after.ledger_spec()@),
            forall|d: int| 0 <= d < devices@.len() ==> (#[trigger] devices@[d]).well_formed(after),
            nvme_well_formed(siblings, after),
            forall|i: int|
                0 <= i < siblings@.len() ==> nvme_pair_disjoint(&siblings@[i], after_nvme)
                    && nvme_pair_disjoint(after_nvme, &siblings@[i]),
            #[cfg(feature = "rdma")]
            forall|p: int|
                0 <= p < peers@.len() ==> (#[trigger] peers@[p]).well_formed(after),
            #[cfg(feature = "rdma")]
            forall|p: int|
                0 <= p < peers@.len() ==> {
                    let pulls = (#[trigger] peers@[p]).pending_pulls@;
                    forall|k: int, j: int|
                        0 <= k < after_nvme.pending_transfers_spec().len() && 0 <= j < pulls.len()
                            ==> ((#[trigger] after_nvme.pending_transfers_spec()[k]) matches Some(
                            op,
                        ) ==> op.hop.dst_frame != (#[trigger] pulls[j]).pull.handle.frame)
                },
    {
        hide(CacheCore::well_formed);
        let fp = before_nvme.poll_footprint();
        lemma_nvme_poll_untouched_siblings(old_nvme@, siblings, before_nvme, ni, before);
        lemma_peer_pulls_untouched_by_nvme_poll(peers, old_nvme, ni);
        Self::lemma_preserve_siblings(before, after, fp, hosts, host_ctx, devices, siblings, peers);
        assert forall|i: int| 0 <= i < siblings@.len() implies nvme_pair_disjoint(
            &siblings@[i],
            after_nvme,
        ) && nvme_pair_disjoint(after_nvme, &siblings@[i]) by {
            let orig = if i < ni {
                i
            } else {
                i + 1
            };
            assert(siblings@[i] == old_nvme@[orig]);
            if orig < ni {
                assert(nvme_pair_disjoint(&old_nvme@[orig], &old_nvme@[ni]));
            } else {
                assert(nvme_pair_disjoint(&old_nvme@[ni], &old_nvme@[orig]));
            }
            assert forall|ka: int, kb: int|
                0 <= ka < siblings@[i].pending_transfers_spec().len() && 0 <= kb
                    < after_nvme.pending_transfers_spec().len() implies match (#[trigger]
                siblings@[i].pending_transfers_spec()[ka],
                #[trigger] after_nvme.pending_transfers_spec()[kb],
            ) {
                (Some(op_a), Some(op_b)) => op_a.hop.dst_frame != op_b.hop.dst_frame
                    && op_a.hop.src_lease.slot_spec() != op_b.hop.src_lease.slot_spec(),
                _ => true,
            } by {
                if after_nvme.pending_transfers_spec()[kb].is_some() {
                    assert(after_nvme.pending_transfers_spec()[kb]
                        == before_nvme.pending_transfers_spec()[kb]);
                }
            }
            assert forall|ka: int, kb: int|
                0 <= ka < after_nvme.pending_transfers_spec().len() && 0 <= kb
                    < siblings@[i].pending_transfers_spec().len() implies match (#[trigger]
                after_nvme.pending_transfers_spec()[ka],
                #[trigger] siblings@[i].pending_transfers_spec()[kb],
            ) {
                (Some(op_a), Some(op_b)) => op_a.hop.dst_frame != op_b.hop.dst_frame
                    && op_a.hop.src_lease.slot_spec() != op_b.hop.src_lease.slot_spec(),
                _ => true,
            } by {
                if after_nvme.pending_transfers_spec()[ka].is_some() {
                    assert(after_nvme.pending_transfers_spec()[ka]
                        == before_nvme.pending_transfers_spec()[ka]);
                }
            }
        }
        #[cfg(feature = "rdma")]
        {
            assert forall|p: int| 0 <= p < peers@.len() implies {
                let pulls = (#[trigger] peers@[p]).pending_pulls@;
                forall|k: int, j: int|
                    0 <= k < after_nvme.pending_transfers_spec().len() && 0 <= j < pulls.len() ==> (
                    (#[trigger] after_nvme.pending_transfers_spec()[k]) matches Some(op)
                        ==> op.hop.dst_frame != (#[trigger] pulls[j]).pull.handle.frame)
            } by {
                let pulls = peers@[p].pending_pulls@;
                assert forall|k: int, j: int|
                    0 <= k < after_nvme.pending_transfers_spec().len() && 0 <= j
                        < pulls.len() implies ((
                #[trigger] after_nvme.pending_transfers_spec()[k]) matches Some(op)
                    ==> op.hop.dst_frame != (#[trigger] pulls[j]).pull.handle.frame) by {
                    if after_nvme.pending_transfers_spec()[k].is_some() {
                        assert(after_nvme.pending_transfers_spec()[k]
                            == old_nvme@[ni].pending_transfers_spec()[k]);
                    }
                }
            }
        }
    }

    pub(super) fn check_fresh_arena_constraints(&self, arena: ArenaId, block_size: usize) -> (r:
        Result<(), CoreError>)
        requires
            self.well_formed(),
        ensures
            r.is_ok() ==> block_size > 0 && (forall|i: int|
                0 <= i < self.arenas@.len() && (#[trigger] self.arenas@[i]).id == arena
                    ==> self.arenas@[i].block_size == block_size),
    {
        if block_size == 0 {
            return Err(CoreError::InvalidArgument);
        }
        let mut i: usize = 0;
        while i < self.arenas.len()
            invariant
                i <= self.arenas@.len(),
                forall|k: int|
                    0 <= k < i && (#[trigger] self.arenas@[k]).id == arena
                        ==> self.arenas@[k].block_size == block_size,
            decreases self.arenas@.len() - i,
        {
            if self.arenas[i].id.0 == arena.0 && self.arenas[i].block_size != block_size {
                return Err(CoreError::InvalidArgument);
            }
            i += 1;
        }
        Ok(())
    }

    /// Dynamically register a Host DRAM slab inside `arena` (`LOCAL_SLOT_DRAM`).
    pub fn add_host_arena(
        &mut self,
        arena: ArenaId,
        block_size: usize,
        reserved_prefix_blocks: u32,
        backing: HostArenaBacking,
        Tracked(instance): Tracked<&TransferInstance>,
        Tracked(alloc): Tracked<&mut AllocSource>,
        Tracked(source): Tracked<EventSourceToken>,
    ) -> (r: BackendResult<TierId>)
        requires
            old(self).well_formed(),
            instance.id() == old(self).core_spec().instance_id(),
            old(alloc).well_formed(),
            old(alloc).id() == old(self).core_spec().instance_id(),
            old(alloc).node() == old(self).core_spec().node(),
            alloc_fresh_for_core(*old(alloc), &old(self).core_spec()),
            source.well_formed(),
            source.id() == old(self).core_spec().instance_id(),
            source.node() == old(self).core_spec().node(),
            source.source().is_host(),
            source_fresh_for_ledger(source, old(self).core_spec().ledger_spec()@),
            source.source() != old(self).host_ctx_spec().source@.source(),
            forall|h: int|
                0 <= h < old(self).hosts_spec()@.len() ==> source.source() != (#[trigger] old(
                    self,
                ).hosts_spec()@[h]).ctx_spec().source@.source(),
            backing matches HostArenaBacking::External { slab, .. } ==> slab.well_formed(),
        ensures
            final(self).well_formed(),
            final(alloc).well_formed(),
            final(alloc).id() == old(alloc).id(),
            final(alloc).node() == old(alloc).node(),
            alloc_fresh_for_core(*final(alloc), &final(self).core_spec()),
    {
        hide(CacheCore::well_formed);
        self.check_fresh_arena_constraints(arena, block_size)?;
        let mut h_idx: usize = 0;
        while h_idx < self.hosts.len()
            invariant
                h_idx <= self.hosts@.len(),
                forall|k: int| 0 <= k < h_idx ==> (#[trigger] self.hosts@[k]).arena_spec() != arena,
            decreases self.hosts@.len() - h_idx,
        {
            if self.hosts[h_idx].arena_id().0 == arena.0 {
                return Err(CoreError::WouldConflict);
            }
            h_idx += 1;
        }
        #[cfg(feature = "nvme")]
        {
            let align_val = match &backing {
                HostArenaBacking::Owned { align, .. } => *align,
                HostArenaBacking::External { slab, .. } => slab.alignment(),
            };
            let mut n_idx: usize = 0;
            while n_idx < self.nvme.len()
                invariant
                    n_idx <= self.nvme@.len(),
                    forall|k: int|
                        0 <= k < n_idx && (#[trigger] self.nvme@[k]).arena_spec() == arena
                            ==> align_val % (DIRECT_IO_ALIGNMENT as usize) == 0,
                decreases self.nvme@.len() - n_idx,
            {
                if self.nvme[n_idx].arena_id().0 == arena.0 && align_val % (
                DIRECT_IO_ALIGNMENT as usize) != 0 {
                    return Err(CoreError::InvalidArgument);
                }
                n_idx += 1;
            }
        }
        let ghost before = self.core;
        let host = match backing {
            HostArenaBacking::Owned { num_frames, align } => {
                HostBackend::new_in_arena(
                    &mut self.core,
                    Tracked(instance),
                    Tracked(alloc),
                    Tracked(source),
                    arena,
                    LOCAL_SLOT_DRAM,
                    num_frames,
                    align,
                    block_size,
                    reserved_prefix_blocks,
                )?
            },
            HostArenaBacking::External { slab, num_frames } => {
                HostBackend::from_external_in_arena(
                    &mut self.core,
                    Tracked(instance),
                    Tracked(alloc),
                    Tracked(source),
                    arena,
                    LOCAL_SLOT_DRAM,
                    slab,
                    num_frames,
                    block_size,
                    reserved_prefix_blocks,
                )?
            },
        };
        let tier = host.tier_id();
        let ghost prev_hosts = self.hosts@;
        let ghost prev_arenas = self.arenas@;
        proof {
            lemma_core_wf_facts(&before);
            lemma_core_wf_facts(&self.core);
            Self::lemma_preserve_siblings_tier_append(
                &before,
                &self.core,
                &self.hosts,
                &self.host_ctx,
                &self.devices,
                &self.nvme,
                &self.peers,
            );
            assert forall|h: int| 0 <= h < self.hosts@.len() implies {
                &&& (#[trigger] self.hosts@[h]).tier_spec() != host.tier_spec()
                &&& self.hosts@[h].timeline_spec() != host.timeline_spec()
                &&& self.hosts@[h].ctx_spec().source@.source() != host.ctx_spec().source@.source()
            } by {
                assert(self.hosts@[h] == old(self).hosts_spec()@[h]);
                assert(self.hosts@[h].tier_spec().index() < before.tiers_spec().len());
                assert(self.hosts@[h].timeline_spec() < before.timelines_spec().count_spec());
            }
            assert forall|d: int| 0 <= d < self.devices@.len() implies (
            #[trigger] self.devices@[d]).timeline_id_spec() != host.timeline_spec() by {
                self.devices@[d].lemma_device_layout(&before);
                assert(self.devices@[d].timeline_id_spec() < before.timelines_spec().count_spec());
            }
            #[cfg(feature = "nvme")]
            {
                assert forall|n: int| 0 <= n < self.nvme@.len() implies (
                #[trigger] self.nvme@[n]).timeline_spec() != host.timeline_spec() by {
                    assert(self.nvme@[n].timeline_spec() < before.timelines_spec().count_spec());
                }
            }
            #[cfg(feature = "rdma")]
            {
                reveal(PeerSession::well_formed);
                assert forall|p: int| 0 <= p < self.peers@.len() implies (
                #[trigger] self.peers@[p]).rdma.timeline_id != host.timeline_spec() by {
                    assert(self.peers@[p].rdma.well_formed(&before));
                    assert(self.peers@[p].rdma.timeline_id < before.timelines_spec().count_spec());
                }
            }
        }
        self.hosts.push(host);
        Self::upsert_arena_dram_meta(
            &mut self.arenas,
            arena,
            block_size,
            reserved_prefix_blocks,
            tier,
        );
        proof {
            assert forall|d: int| 0 <= d < self.devices@.len() implies ((
            #[trigger] self.devices@[d]).pinned_host_layout_spec() matches Some((ht, hf, hn))
                ==> exists|h: int|
                0 <= h < self.hosts@.len() && (#[trigger] self.hosts@[h]).tier_spec() == ht
                    && self.hosts@[h].first_frame_spec() == hf && self.hosts@[h].num_frames_spec()
                    == hn && self.hosts@[h].arena_spec()
                    == self.devices@[d].device_arena_spec()) by {
                if let Some((ht, hf, hn)) = self.devices@[d].pinned_host_layout_spec() {
                    let h = choose|h: int|
                        0 <= h < prev_hosts.len() && (#[trigger] prev_hosts[h]).tier_spec() == ht
                            && prev_hosts[h].first_frame_spec() == hf
                            && prev_hosts[h].num_frames_spec() == hn && prev_hosts[h].arena_spec()
                            == self.devices@[d].device_arena_spec();
                    assert(self.hosts@[h] == prev_hosts[h]);
                }
            }
            assert forall|i: int| 0 <= i < self.arenas@.len() implies {
                let a = #[trigger] self.arenas@[i];
                &&& a.block_size > 0
                &&& (a.gpu_tier matches Some(t) ==> exists|d: int|
                    0 <= d < self.devices@.len() && (#[trigger] self.devices@[d]).device_tier_spec()
                        == t && self.devices@[d].device_arena_spec() == a.id
                        && self.core.frames_spec().tier_frame_size(t) == a.block_size)
                &&& (a.dram_tier matches Some(t) ==> exists|h: int|
                    0 <= h < self.hosts@.len() && (#[trigger] self.hosts@[h]).tier_spec() == t
                        && self.hosts@[h].arena_spec() == a.id
                        && self.core.frames_spec().tier_frame_size(t) == a.block_size)
                &&& (a.nvme_tier matches Some(t) ==> {
                    #[cfg(feature = "nvme")]
                    let ok = exists|n: int|
                        0 <= n < self.nvme@.len() && (#[trigger] self.nvme@[n]).tier_spec() == t
                            && self.nvme@[n].arena_spec() == a.id
                            && self.core.frames_spec().tier_frame_size(t) == a.block_size;
                    #[cfg(not(feature = "nvme"))]
                    let ok = false;
                    ok
                })
            } by {
                let a = self.arenas@[i];
                if a.id == arena {
                    assert(self.hosts@[prev_hosts.len() as int].tier_spec() == tier);
                } else {
                    let k = choose|k: int|
                        0 <= k < prev_arenas.len() && (#[trigger] prev_arenas[k]) == a;
                    if let Some(t) = a.dram_tier {
                        let h = choose|h: int|
                            0 <= h < prev_hosts.len() && (#[trigger] prev_hosts[h]).tier_spec() == t
                                && prev_hosts[h].arena_spec() == a.id
                                && before.frames_spec().tier_frame_size(t) == a.block_size;
                        assert(self.hosts@[h] == prev_hosts[h]);
                    }
                }
                if let Some(t) = a.gpu_tier {
                    let k = choose|k: int|
                        0 <= k < prev_arenas.len() && (#[trigger] prev_arenas[k]).id == a.id
                            && prev_arenas[k].gpu_tier == Some(t) && prev_arenas[k].block_size
                            == a.block_size;
                    let d = choose|d: int|
                        0 <= d < self.devices@.len() && (
                        #[trigger] self.devices@[d]).device_tier_spec() == t
                            && self.devices@[d].device_arena_spec() == a.id
                            && before.frames_spec().tier_frame_size(t) == a.block_size;
                    self.devices@[d].lemma_device_layout(&before);
                    assert(self.core.frames_spec().tier_frame_sizes_spec()@[t.index() as int]
                        == before.frames_spec().tier_frame_sizes_spec()@[t.index() as int]);
                }
                #[cfg(feature = "nvme")]
                if let Some(t) = a.nvme_tier {
                    let k = choose|k: int|
                        0 <= k < prev_arenas.len() && (#[trigger] prev_arenas[k]).id == a.id
                            && prev_arenas[k].nvme_tier == Some(t) && prev_arenas[k].block_size
                            == a.block_size;
                    let n = choose|n: int|
                        0 <= n < self.nvme@.len() && (#[trigger] self.nvme@[n]).tier_spec() == t
                            && self.nvme@[n].arena_spec() == a.id
                            && before.frames_spec().tier_frame_size(t) == a.block_size;
                    assert(self.core.frames_spec().tier_frame_sizes_spec()@[t.index() as int]
                        == before.frames_spec().tier_frame_sizes_spec()@[t.index() as int]);
                }
            }
        }
        Ok(tier)
    }

    /// Dynamically register a GPU device slab inside `arena` (`LOCAL_SLOT_GPU`).
    pub fn add_device_arena(
        &mut self,
        arena: ArenaId,
        block_size: usize,
        reserved_prefix_blocks: u32,
        init: D::ArenaInit,
        Tracked(instance): Tracked<&TransferInstance>,
        Tracked(alloc): Tracked<&mut AllocSource>,
        Tracked(stream_source): Tracked<EventSourceToken>,
    ) -> (r: BackendResult<TierId>)
        requires
            old(self).well_formed(),
            D::arena_init_valid(&init),
            instance.id() == old(self).core_spec().instance_id(),
            old(alloc).well_formed(),
            old(alloc).id() == old(self).core_spec().instance_id(),
            old(alloc).node() == old(self).core_spec().node(),
            alloc_fresh_for_core(*old(alloc), &old(self).core_spec()),
            stream_source.well_formed(),
            stream_source.id() == old(self).core_spec().instance_id(),
            stream_source.node() == old(self).core_spec().node(),
            stream_source.source().is_cuda_stream(),
            stream_source.next_seq() == 0,
            source_fresh_for_ledger(stream_source, old(self).core_spec().ledger_spec()@),
            forall|d: int|
                0 <= d < old(self).devices_spec()@.len() ==> stream_source.source() != (
                #[trigger] old(self).devices_spec()@[d]).event_source_spec(),
        ensures
            final(self).well_formed(),
            final(alloc).well_formed(),
            final(alloc).id() == old(alloc).id(),
            final(alloc).node() == old(alloc).node(),
            alloc_fresh_for_core(*final(alloc), &final(self).core_spec()),
    {
        hide(CacheCore::well_formed);
        self.check_fresh_arena_constraints(arena, block_size)?;
        let mut d_idx: usize = 0;
        while d_idx < self.devices.len()
            invariant
                d_idx <= self.devices@.len(),
                forall|k: int|
                    0 <= k < d_idx ==> (#[trigger] self.devices@[k]).device_arena_spec() != arena,
            decreases self.devices@.len() - d_idx,
        {
            if self.devices[d_idx].device_arena_id().0 == arena.0 {
                return Err(CoreError::WouldConflict);
            }
            d_idx += 1;
        }
        let ghost before = self.core;
        let dev = D::create_in_arena(
            &mut self.core,
            Tracked(instance),
            Tracked(alloc),
            Tracked(stream_source),
            arena,
            LOCAL_SLOT_GPU,
            block_size,
            reserved_prefix_blocks,
            init,
        )?;
        let tier = dev.device_tier_id();
        let ghost prev_devices = self.devices@;
        let ghost prev_arenas = self.arenas@;
        proof {
            lemma_core_wf_facts(&before);
            lemma_core_wf_facts(&self.core);
            Self::lemma_preserve_siblings_tier_append(
                &before,
                &self.core,
                &self.hosts,
                &self.host_ctx,
                &self.devices,
                &self.nvme,
                &self.peers,
            );
            dev.lemma_device_layout(&self.core);
            dev.lemma_pending_put_model();
            dev.lemma_pending_put_bindings(self.pending_device_bindings@);
            assert(dev.pinned_host_layout_spec() is None);
            assert(device_put_binding_versions(dev.pending_puts_spec()) =~= ISet::empty());
            assert forall|h: int| 0 <= h < self.hosts@.len() implies dev.timeline_id_spec() != (
            #[trigger] self.hosts@[h]).timeline_spec() by {
                assert(self.hosts@[h].timeline_spec() < before.timelines_spec().count_spec());
            }
            assert forall|d: int| 0 <= d < self.devices@.len() implies {
                &&& dev.timeline_id_spec() != (#[trigger] self.devices@[d]).timeline_id_spec()
                &&& dev.device_tier_spec() != self.devices@[d].device_tier_spec()
                &&& dev.event_source_spec() != self.devices@[d].event_source_spec()
                &&& device_put_binding_versions(self.devices@[d].pending_puts_spec()).disjoint(
                    device_put_binding_versions(dev.pending_puts_spec()),
                )
            } by {
                self.devices@[d].lemma_device_layout(&before);
                assert(self.devices@[d] == old(self).devices_spec()@[d]);
                assert(self.devices@[d].timeline_id_spec() < before.timelines_spec().count_spec());
                assert(self.devices@[d].device_tier_spec().index() < before.tiers_spec().len());
                assert(dev.event_source_spec() == stream_source.source());
                assert(stream_source.source() != old(self).devices_spec()@[d].event_source_spec());
                assert(device_put_binding_versions(self.devices@[d].pending_puts_spec()).disjoint(
                    ISet::empty(),
                ));
            }
            #[cfg(feature = "nvme")]
            {
                assert forall|n: int| 0 <= n < self.nvme@.len() implies (
                #[trigger] self.nvme@[n]).timeline_spec() != dev.timeline_id_spec() by {
                    assert(self.nvme@[n].timeline_spec() < before.timelines_spec().count_spec());
                }
            }
            #[cfg(feature = "rdma")]
            {
                reveal(PeerSession::well_formed);
                assert forall|p: int| 0 <= p < self.peers@.len() implies (
                #[trigger] self.peers@[p]).rdma.timeline_id != dev.timeline_id_spec() by {
                    assert(self.peers@[p].rdma.well_formed(&before));
                    assert(self.peers@[p].rdma.timeline_id < before.timelines_spec().count_spec());
                }
            }
        }
        self.devices.push(dev);
        Self::upsert_arena_gpu_meta(
            &mut self.arenas,
            arena,
            block_size,
            reserved_prefix_blocks,
            tier,
        );
        proof {
            assert forall|i: int| 0 <= i < self.arenas@.len() implies {
                let a = #[trigger] self.arenas@[i];
                &&& a.block_size > 0
                &&& (a.gpu_tier matches Some(t) ==> exists|d: int|
                    0 <= d < self.devices@.len() && (#[trigger] self.devices@[d]).device_tier_spec()
                        == t && self.devices@[d].device_arena_spec() == a.id
                        && self.core.frames_spec().tier_frame_size(t) == a.block_size)
                &&& (a.dram_tier matches Some(t) ==> exists|h: int|
                    0 <= h < self.hosts@.len() && (#[trigger] self.hosts@[h]).tier_spec() == t
                        && self.hosts@[h].arena_spec() == a.id
                        && self.core.frames_spec().tier_frame_size(t) == a.block_size)
                &&& (a.nvme_tier matches Some(t) ==> {
                    #[cfg(feature = "nvme")]
                    let ok = exists|n: int|
                        0 <= n < self.nvme@.len() && (#[trigger] self.nvme@[n]).tier_spec() == t
                            && self.nvme@[n].arena_spec() == a.id
                            && self.core.frames_spec().tier_frame_size(t) == a.block_size;
                    #[cfg(not(feature = "nvme"))]
                    let ok = false;
                    ok
                })
            } by {
                let a = self.arenas@[i];
                if a.id == arena {
                    assert(self.devices@[prev_devices.len() as int].device_tier_spec() == tier);
                } else {
                    let k = choose|k: int|
                        0 <= k < prev_arenas.len() && (#[trigger] prev_arenas[k]) == a;
                    if let Some(t) = a.gpu_tier {
                        let d = choose|d: int|
                            0 <= d < prev_devices.len() && (
                            #[trigger] prev_devices[d]).device_tier_spec() == t
                                && prev_devices[d].device_arena_spec() == a.id
                                && before.frames_spec().tier_frame_size(t) == a.block_size;
                        prev_devices[d].lemma_device_layout(&before);
                        assert(self.devices@[d] == prev_devices[d]);
                    }
                }
                if let Some(t) = a.dram_tier {
                    let k = choose|k: int|
                        0 <= k < prev_arenas.len() && (#[trigger] prev_arenas[k]).id == a.id
                            && prev_arenas[k].dram_tier == Some(t) && prev_arenas[k].block_size
                            == a.block_size;
                    let h = choose|h: int|
                        0 <= h < self.hosts@.len() && (#[trigger] self.hosts@[h]).tier_spec() == t
                            && self.hosts@[h].arena_spec() == a.id
                            && before.frames_spec().tier_frame_size(t) == a.block_size;
                    assert(self.core.frames_spec().tier_frame_sizes_spec()@[t.index() as int]
                        == before.frames_spec().tier_frame_sizes_spec()@[t.index() as int]);
                }
                #[cfg(feature = "nvme")]
                if let Some(t) = a.nvme_tier {
                    let k = choose|k: int|
                        0 <= k < prev_arenas.len() && (#[trigger] prev_arenas[k]).id == a.id
                            && prev_arenas[k].nvme_tier == Some(t) && prev_arenas[k].block_size
                            == a.block_size;
                    let n = choose|n: int|
                        0 <= n < self.nvme@.len() && (#[trigger] self.nvme@[n]).tier_spec() == t
                            && self.nvme@[n].arena_spec() == a.id
                            && before.frames_spec().tier_frame_size(t) == a.block_size;
                    assert(self.core.frames_spec().tier_frame_sizes_spec()@[t.index() as int]
                        == before.frames_spec().tier_frame_sizes_spec()@[t.index() as int]);
                }
            }
        }
        Ok(tier)
    }

    /// Dynamically register a per-arena NVMe `NvmeBackend` (`LOCAL_SLOT_NVME`).
    #[cfg(feature = "nvme")]
    pub fn add_nvme_arena(
        &mut self,
        arena: ArenaId,
        block_size: usize,
        spec: NvmeArenaSpec<'_>,
        Tracked(instance): Tracked<&TransferInstance>,
        Tracked(alloc): Tracked<&mut AllocSource>,
        Tracked(ring_source): Tracked<EventSourceToken>,
    ) -> (r: BackendResult<TierId>)
        requires
            old(self).well_formed(),
            instance.id() == old(self).core_spec().instance_id(),
            old(alloc).well_formed(),
            old(alloc).id() == old(self).core_spec().instance_id(),
            old(alloc).node() == old(self).core_spec().node(),
            alloc_fresh_for_core(*old(alloc), &old(self).core_spec()),
            ring_source.well_formed(),
            ring_source.id() == old(self).core_spec().instance_id(),
            ring_source.node() == old(self).core_spec().node(),
            ring_source.source().is_io_uring(),
        ensures
            final(self).well_formed(),
            final(alloc).well_formed(),
            final(alloc).id() == old(alloc).id(),
            final(alloc).node() == old(alloc).node(),
            alloc_fresh_for_core(*final(alloc), &final(self).core_spec()),
    {
        hide(CacheCore::well_formed);
        self.check_fresh_arena_constraints(arena, block_size)?;
        let mut n_idx: usize = 0;
        while n_idx < self.nvme.len()
            invariant
                n_idx <= self.nvme@.len(),
                forall|k: int| 0 <= k < n_idx ==> (#[trigger] self.nvme@[k]).arena_spec() != arena,
            decreases self.nvme@.len() - n_idx,
        {
            if self.nvme[n_idx].arena_id().0 == arena.0 {
                return Err(CoreError::WouldConflict);
            }
            n_idx += 1;
        }
        let mut h_idx: usize = 0;
        while h_idx < self.hosts.len()
            invariant
                h_idx <= self.hosts@.len(),
                forall|k: int|
                    0 <= k < h_idx && (#[trigger] self.hosts@[k]).arena_spec() == arena
                        ==> self.hosts@[k].buffer_spec().align() % (DIRECT_IO_ALIGNMENT as usize)
                        == 0,
            decreases self.hosts@.len() - h_idx,
        {
            if self.hosts[h_idx].arena_id().0 == arena.0 && self.hosts[h_idx].buffer().alignment()
                % (DIRECT_IO_ALIGNMENT as usize) != 0 {
                return Err(CoreError::InvalidArgument);
            }
            h_idx += 1;
        }
        let ghost before = self.core;
        let nvme = NvmeBackend::new_with_slab(
            &mut self.core,
            &self.host_ctx,
            Tracked(instance),
            Tracked(alloc),
            Tracked(ring_source),
            arena,
            LOCAL_SLOT_NVME,
            spec.path,
            spec.base_offset,
            spec.num_frames,
            spec.ring_entries,
            spec.create_if_missing,
            block_size,
            0,
        )?;
        let tier = nvme.tier_id();
        let ghost prev_nvme = self.nvme@;
        let ghost prev_arenas = self.arenas@;
        proof {
            lemma_core_wf_facts(&before);
            lemma_core_wf_facts(&self.core);
            Self::lemma_preserve_siblings_tier_append(
                &before,
                &self.core,
                &self.hosts,
                &self.host_ctx,
                &self.devices,
                &self.nvme,
                &self.peers,
            );
            assert forall|h: int| 0 <= h < self.hosts@.len() implies nvme.timeline_spec() != (
            #[trigger] self.hosts@[h]).timeline_spec() by {
                assert(self.hosts@[h].timeline_spec() < before.timelines_spec().count_spec());
            }
            assert forall|d: int| 0 <= d < self.devices@.len() implies nvme.timeline_spec() != (
            #[trigger] self.devices@[d]).timeline_id_spec() by {
                self.devices@[d].lemma_device_layout(&before);
                assert(self.devices@[d].timeline_id_spec() < before.timelines_spec().count_spec());
            }
            assert forall|n: int| 0 <= n < self.nvme@.len() implies {
                &&& nvme.timeline_spec() != (#[trigger] self.nvme@[n]).timeline_spec()
                &&& nvme.tier_spec() != self.nvme@[n].tier_spec()
                &&& nvme_pair_disjoint(&self.nvme@[n], &nvme)
            } by {
                assert(self.nvme@[n].timeline_spec() < before.timelines_spec().count_spec());
                assert(self.nvme@[n].tier_spec().index() < before.tiers_spec().len());
            }
            #[cfg(feature = "rdma")]
            {
                reveal(PeerSession::well_formed);
                assert forall|p: int| 0 <= p < self.peers@.len() implies (
                #[trigger] self.peers@[p]).rdma.timeline_id != nvme.timeline_spec() by {
                    assert(self.peers@[p].rdma.well_formed(&before));
                    assert(self.peers@[p].rdma.timeline_id < before.timelines_spec().count_spec());
                }
            }
        }
        self.nvme.push(nvme);
        Self::upsert_arena_nvme_meta(&mut self.arenas, arena, block_size, tier);
        proof {
            assert(nvme_pairwise_disjoint(self.nvme@)) by {
                assert forall|i: int, j: int|
                    0 <= i < j < self.nvme@.len() implies nvme_pair_disjoint(
                    #[trigger] &self.nvme@[i],
                    #[trigger] &self.nvme@[j],
                ) by {
                    if j == prev_nvme.len() {
                        assert(self.nvme@[i] == prev_nvme[i]);
                    } else {
                        assert(self.nvme@[i] == prev_nvme[i]);
                        assert(self.nvme@[j] == prev_nvme[j]);
                    }
                }
            }
            #[cfg(feature = "rdma")]
            {
                assert forall|p: int| 0 <= p < self.peers@.len() implies nvme_peer_pulls_disjoint(
                    &self.nvme,
                    (#[trigger] self.peers@[p]).pending_pulls@,
                ) by {
                    let pulls = self.peers@[p].pending_pulls@;
                    assert forall|n: int, k: int, j: int|
                        0 <= n < self.nvme@.len() && 0 <= k
                            < self.nvme@[n].pending_transfers_spec().len() && 0 <= j
                            < pulls.len() implies ((
                    #[trigger] self.nvme@[n].pending_transfers_spec()[k]) matches Some(op)
                        ==> op.hop.dst_frame != (#[trigger] pulls[j]).pull.handle.frame) by {
                        if n < prev_nvme.len() {
                            assert(self.nvme@[n] == prev_nvme[n]);
                        } else {
                            assert(self.nvme@[n].pending_transfers_spec()[k].is_none());
                        }
                    }
                }
            }
            assert forall|i: int| 0 <= i < self.arenas@.len() implies {
                let a = #[trigger] self.arenas@[i];
                &&& a.block_size > 0
                &&& (a.gpu_tier matches Some(t) ==> exists|d: int|
                    0 <= d < self.devices@.len() && (#[trigger] self.devices@[d]).device_tier_spec()
                        == t && self.devices@[d].device_arena_spec() == a.id
                        && self.core.frames_spec().tier_frame_size(t) == a.block_size)
                &&& (a.dram_tier matches Some(t) ==> exists|h: int|
                    0 <= h < self.hosts@.len() && (#[trigger] self.hosts@[h]).tier_spec() == t
                        && self.hosts@[h].arena_spec() == a.id
                        && self.core.frames_spec().tier_frame_size(t) == a.block_size)
                &&& (a.nvme_tier matches Some(t) ==> exists|n: int|
                    0 <= n < self.nvme@.len() && (#[trigger] self.nvme@[n]).tier_spec() == t
                        && self.nvme@[n].arena_spec() == a.id
                        && self.core.frames_spec().tier_frame_size(t) == a.block_size)
            } by {
                let a = self.arenas@[i];
                if a.id == arena {
                    assert(self.nvme@[prev_nvme.len() as int].tier_spec() == tier);
                } else {
                    let k = choose|k: int|
                        0 <= k < prev_arenas.len() && (#[trigger] prev_arenas[k]) == a;
                    if let Some(t) = a.nvme_tier {
                        let n = choose|n: int|
                            0 <= n < prev_nvme.len() && (#[trigger] prev_nvme[n]).tier_spec() == t
                                && prev_nvme[n].arena_spec() == a.id
                                && before.frames_spec().tier_frame_size(t) == a.block_size;
                        assert(self.nvme@[n] == prev_nvme[n]);
                    }
                }
                if let Some(t) = a.gpu_tier {
                    let k = choose|k: int|
                        0 <= k < prev_arenas.len() && (#[trigger] prev_arenas[k]).id == a.id
                            && prev_arenas[k].gpu_tier == Some(t) && prev_arenas[k].block_size
                            == a.block_size;
                    let d = choose|d: int|
                        0 <= d < self.devices@.len() && (
                        #[trigger] self.devices@[d]).device_tier_spec() == t
                            && self.devices@[d].device_arena_spec() == a.id
                            && before.frames_spec().tier_frame_size(t) == a.block_size;
                    self.devices@[d].lemma_device_layout(&before);
                    assert(self.core.frames_spec().tier_frame_sizes_spec()@[t.index() as int]
                        == before.frames_spec().tier_frame_sizes_spec()@[t.index() as int]);
                }
                if let Some(t) = a.dram_tier {
                    let k = choose|k: int|
                        0 <= k < prev_arenas.len() && (#[trigger] prev_arenas[k]).id == a.id
                            && prev_arenas[k].dram_tier == Some(t) && prev_arenas[k].block_size
                            == a.block_size;
                    let h = choose|h: int|
                        0 <= h < self.hosts@.len() && (#[trigger] self.hosts@[h]).tier_spec() == t
                            && self.hosts@[h].arena_spec() == a.id
                            && before.frames_spec().tier_frame_size(t) == a.block_size;
                    assert(self.core.frames_spec().tier_frame_sizes_spec()@[t.index() as int]
                        == before.frames_spec().tier_frame_sizes_spec()@[t.index() as int]);
                }
            }
        }
        Ok(tier)
    }

    /// Pin an arena's Host DRAM slab onto the matching arena's device backend
    /// for H2D/D2H transfers.
    pub fn attach_pinned_host_for_arena(&mut self, arena: ArenaId) -> (r: BackendResult<()>)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).core_spec() == old(self).core_spec(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).peers_spec() == old(self).peers_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
    {
        let Some(hi) = self.host_index_for_arena(arena) else {
            return Err(CoreError::UnsupportedTier);
        };
        let Some(di) = self.device_index_for_arena(arena) else {
            return Err(CoreError::UnsupportedTier);
        };
        if self.devices[di].has_pinned_host() {
            return Ok(());
        }
        let ghost old_devices = self.devices@;
        let mut dev = self.devices.remove(di);
        let res = dev.attach_pinned_host(&self.core, &self.hosts[hi]);
        self.devices.insert(di, dev);
        proof {
            assert(self.devices@.len() == old_devices.len());
            assert forall|d: int| 0 <= d < self.devices@.len() && d != di as int implies (
            #[trigger] self.devices@[d]) == old_devices[d] by {}
            if res.is_ok() {
                assert(self.devices@[di as int].pinned_host_layout_spec() == Some(
                    (
                        self.hosts@[hi as int].tier_spec(),
                        self.hosts@[hi as int].first_frame_spec(),
                        self.hosts@[hi as int].num_frames_spec(),
                    ),
                ));
                assert(self.hosts@[hi as int].tier_spec() == self.hosts@[hi as int].tier_spec());
            }
            assert forall|i: int| 0 <= i < self.arenas@.len() implies ((
            #[trigger] self.arenas@[i]).gpu_tier matches Some(t) ==> exists|d: int|
                0 <= d < self.devices@.len() && (#[trigger] self.devices@[d]).device_tier_spec()
                    == t && self.devices@[d].device_arena_spec() == self.arenas@[i].id
                    && self.core.frames_spec().tier_frame_size(t)
                    == self.arenas@[i].block_size) by {
                if let Some(t) = self.arenas@[i].gpu_tier {
                    let d = choose|d: int|
                        0 <= d < old_devices.len() && (#[trigger] old_devices[d]).device_tier_spec()
                            == t && old_devices[d].device_arena_spec() == self.arenas@[i].id
                            && self.core.frames_spec().tier_frame_size(t)
                            == self.arenas@[i].block_size;
                    assert(self.devices@[d].device_tier_spec()
                        == old_devices[d].device_tier_spec());
                    assert(self.devices@[d].device_arena_spec()
                        == old_devices[d].device_arena_spec());
                }
            }
        }
        res
    }

    /// Adopt an externally CUDA-pinned Host DRAM slab onto `arena`'s device backend
    /// without calling `cuMemHostRegister` or `cuMemHostUnregister`.
    pub fn attach_external_pinned_host_for_arena(&mut self, arena: ArenaId) -> (r: BackendResult<
        (),
    >)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).core_spec() == old(self).core_spec(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).peers_spec() == old(self).peers_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
    {
        let Some(hi) = self.host_index_for_arena(arena) else {
            return Err(CoreError::UnsupportedTier);
        };
        let Some(di) = self.device_index_for_arena(arena) else {
            return Err(CoreError::UnsupportedTier);
        };
        if self.devices[di].has_pinned_host() {
            return Ok(());
        }
        let ghost old_devices = self.devices@;
        let mut dev = self.devices.remove(di);
        let res = dev.attach_external_pinned_host(&self.core, &self.hosts[hi]);
        self.devices.insert(di, dev);
        proof {
            assert(self.devices@.len() == old_devices.len());
            assert forall|d: int| 0 <= d < self.devices@.len() && d != di as int implies (
            #[trigger] self.devices@[d]) == old_devices[d] by {}
            if res.is_ok() {
                assert(self.devices@[di as int].pinned_host_layout_spec() == Some(
                    (
                        self.hosts@[hi as int].tier_spec(),
                        self.hosts@[hi as int].first_frame_spec(),
                        self.hosts@[hi as int].num_frames_spec(),
                    ),
                ));
                assert(self.hosts@[hi as int].tier_spec() == self.hosts@[hi as int].tier_spec());
            }
            assert forall|i: int| 0 <= i < self.arenas@.len() implies ((
            #[trigger] self.arenas@[i]).gpu_tier matches Some(t) ==> exists|d: int|
                0 <= d < self.devices@.len() && (#[trigger] self.devices@[d]).device_tier_spec()
                    == t && self.devices@[d].device_arena_spec() == self.arenas@[i].id
                    && self.core.frames_spec().tier_frame_size(t)
                    == self.arenas@[i].block_size) by {
                if let Some(t) = self.arenas@[i].gpu_tier {
                    let d = choose|d: int|
                        0 <= d < old_devices.len() && (#[trigger] old_devices[d]).device_tier_spec()
                            == t && old_devices[d].device_arena_spec() == self.arenas@[i].id
                            && self.core.frames_spec().tier_frame_size(t)
                            == self.arenas@[i].block_size;
                    assert(self.devices@[d].device_tier_spec()
                        == old_devices[d].device_tier_spec());
                    assert(self.devices@[d].device_arena_spec()
                        == old_devices[d].device_arena_spec());
                }
            }
        }
        res
    }

    /// Order subsequent H2D / D2H transfers on `arena`'s device backend stream after `event`.
    pub fn wait_event_on_arena_stream(&mut self, arena: ArenaId, event: &D::Event) -> (r:
        BackendResult<()>)
        requires
            old(self).well_formed(),
            event.well_formed(),
            event.observer_spec() == old(self).core_spec().node(),
            event.infos_spec().instance_id() == old(self).core_spec().instance_id(),
            event.infos_spec().map().submap_of(
                old(self).core_spec().ledger_spec()@.submitted.map(),
            ),
            event.recorded_spec().subset_of(event.infos_spec().dom()),
        ensures
            final(self).well_formed(),
            final(self).core_spec() == old(self).core_spec(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).peers_spec() == old(self).peers_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
    {
        hide(CacheCore::well_formed);
        let Some(di) = self.device_index_for_arena(arena) else {
            return Err(CoreError::UnsupportedTier);
        };
        let ghost old_devices = self.devices@;
        let mut dev = self.devices.remove(di);
        let res = dev.wait_event_on_stream(&self.core, event);
        proof {
            dev.lemma_same_config(&old_devices[di as int]);
        }
        self.devices.insert(di, dev);
        proof {
            assert(self.devices@.len() == old_devices.len());
            assert forall|d: int| 0 <= d < self.devices@.len() && d != di as int implies (
            #[trigger] self.devices@[d]) == old_devices[d] by {}
            assert(self.devices@[di as int].same_config(&old_devices[di as int]));
            assert(self.devices@[di as int].device_tier_spec()
                == old_devices[di as int].device_tier_spec());
            assert(self.devices@[di as int].device_arena_spec()
                == old_devices[di as int].device_arena_spec());
            assert(self.devices@[di as int].timeline_id_spec()
                == old_devices[di as int].timeline_id_spec());
            assert(self.devices@[di as int].event_source_spec()
                == old_devices[di as int].event_source_spec());
            assert(self.devices@[di as int].pinned_host_layout_spec()
                == old_devices[di as int].pinned_host_layout_spec());
            assert(self.devices@[di as int].pending_puts_spec()
                == old_devices[di as int].pending_puts_spec());
            assert forall|i: int| 0 <= i < self.arenas@.len() implies ((
            #[trigger] self.arenas@[i]).gpu_tier matches Some(t) ==> exists|d: int|
                0 <= d < self.devices@.len() && (#[trigger] self.devices@[d]).device_tier_spec()
                    == t && self.devices@[d].device_arena_spec() == self.arenas@[i].id
                    && self.core.frames_spec().tier_frame_size(t)
                    == self.arenas@[i].block_size) by {
                if let Some(t) = self.arenas@[i].gpu_tier {
                    let d = choose|d: int|
                        0 <= d < old_devices.len() && (#[trigger] old_devices[d]).device_tier_spec()
                            == t && old_devices[d].device_arena_spec() == self.arenas@[i].id
                            && self.core.frames_spec().tier_frame_size(t)
                            == self.arenas@[i].block_size;
                    assert(self.devices@[d].device_tier_spec()
                        == old_devices[d].device_tier_spec());
                    assert(self.devices@[d].device_arena_spec()
                        == old_devices[d].device_arena_spec());
                }
            }
        }
        res
    }

    pub(super) fn host_index_for_tier(&self, tier: TierId) -> (r: Option<usize>)
        requires
            hosts_well_formed(self.hosts@, &self.host_ctx, &self.core),
        ensures
            match r {
                Some(idx) => idx < self.hosts@.len() && self.hosts@[idx as int].tier_spec() == tier,
                None => forall|h: int|
                    0 <= h < self.hosts@.len() ==> (#[trigger] self.hosts@[h]).tier_spec() != tier,
            },
    {
        let mut i: usize = 0;
        while i < self.hosts.len()
            invariant
                i <= self.hosts@.len(),
                forall|k: int| 0 <= k < i ==> (#[trigger] self.hosts@[k]).tier_spec() != tier,
            decreases self.hosts@.len() - i,
        {
            if self.hosts[i].tier_id().0 == tier.0 {
                return Some(i);
            }
            i += 1;
        }
        None
    }

    pub(super) fn host_index_for_arena(&self, arena: ArenaId) -> (r: Option<usize>)
        requires
            hosts_well_formed(self.hosts@, &self.host_ctx, &self.core),
        ensures
            match r {
                Some(idx) => idx < self.hosts@.len() && self.hosts@[idx as int].arena_spec()
                    == arena,
                None => forall|h: int|
                    0 <= h < self.hosts@.len() ==> (#[trigger] self.hosts@[h]).arena_spec()
                        != arena,
            },
    {
        let mut i: usize = 0;
        while i < self.hosts.len()
            invariant
                i <= self.hosts@.len(),
                forall|k: int| 0 <= k < i ==> (#[trigger] self.hosts@[k]).arena_spec() != arena,
            decreases self.hosts@.len() - i,
        {
            if self.hosts[i].arena_id().0 == arena.0 {
                return Some(i);
            }
            i += 1;
        }
        None
    }

    pub(super) fn host_index_for_frame(&self, frame: FrameId) -> (r: Option<usize>)
        ensures
            match r {
                Some(idx) => idx < self.hosts@.len() && self.hosts@[idx as int].owns(frame),
                None => forall|h: int|
                    0 <= h < self.hosts@.len() ==> !(#[trigger] self.hosts@[h]).owns(frame),
            },
    {
        let mut i: usize = 0;
        while i < self.hosts.len()
            invariant
                i <= self.hosts@.len(),
                forall|k: int| 0 <= k < i ==> !(#[trigger] self.hosts@[k]).owns(frame),
            decreases self.hosts@.len() - i,
        {
            if self.hosts[i].owns_frame(frame) {
                return Some(i);
            }
            i += 1;
        }
        None
    }

    pub(super) fn device_index_for_tier(&self, tier: TierId) -> (r: Option<usize>)
        requires
            devices_well_formed(
                self.devices@,
                self.hosts@,
                self.pending_device_bindings@,
                &self.core,
            ),
        ensures
            match r {
                Some(idx) => idx < self.devices@.len()
                    && self.devices@[idx as int].device_tier_spec() == tier,
                None => forall|d: int|
                    0 <= d < self.devices@.len() ==> (
                    #[trigger] self.devices@[d]).device_tier_spec() != tier,
            },
    {
        let mut i: usize = 0;
        while i < self.devices.len()
            invariant
                i <= self.devices@.len(),
                forall|k: int|
                    0 <= k < i ==> (#[trigger] self.devices@[k]).device_tier_spec() != tier,
            decreases self.devices@.len() - i,
        {
            if self.devices[i].device_tier_id().0 == tier.0 {
                return Some(i);
            }
            i += 1;
        }
        None
    }

    pub(super) fn device_index_for_arena(&self, arena: ArenaId) -> (r: Option<usize>)
        requires
            devices_well_formed(
                self.devices@,
                self.hosts@,
                self.pending_device_bindings@,
                &self.core,
            ),
        ensures
            match r {
                Some(idx) => idx < self.devices@.len()
                    && self.devices@[idx as int].device_arena_spec() == arena,
                None => forall|d: int|
                    0 <= d < self.devices@.len() ==> (
                    #[trigger] self.devices@[d]).device_arena_spec() != arena,
            },
    {
        let mut i: usize = 0;
        while i < self.devices.len()
            invariant
                i <= self.devices@.len(),
                forall|k: int|
                    0 <= k < i ==> (#[trigger] self.devices@[k]).device_arena_spec() != arena,
            decreases self.devices@.len() - i,
        {
            if self.devices[i].device_arena_id().0 == arena.0 {
                return Some(i);
            }
            i += 1;
        }
        None
    }

    pub(super) fn device_index_for_frame(&self, frame: FrameId) -> (r: Option<usize>)
        ensures
            match r {
                Some(idx) => idx < self.devices@.len() && self.devices@[idx as int].owns_device(
                    frame,
                ),
                None => forall|d: int|
                    0 <= d < self.devices@.len() ==> !(#[trigger] self.devices@[d]).owns_device(
                        frame,
                    ),
            },
    {
        let mut i: usize = 0;
        while i < self.devices.len()
            invariant
                i <= self.devices@.len(),
                forall|k: int| 0 <= k < i ==> !(#[trigger] self.devices@[k]).owns_device(frame),
            decreases self.devices@.len() - i,
        {
            if self.devices[i].owns_device_frame(frame) {
                return Some(i);
            }
            i += 1;
        }
        None
    }

    /// Evict a published frame (`Published -> Draining`).
    pub fn evict(&mut self, frame: FrameId) -> (r: BackendResult<()>)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).peers_spec() == old(self).peers_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            final(self).core_spec().node_id_spec() == old(self).core_spec().node_id_spec(),
            final(self).core_spec().instance_id() == old(self).core_spec().instance_id(),
            final(self).core_spec().tiers_spec() == old(self).core_spec().tiers_spec(),
            old(self).core_spec().spec_spec()@.versions_monotonic(
                final(self).core_spec().spec_spec()@,
            ),
            r.is_ok() ==> final(self).core_spec().frames_spec().meta(frame).state == STATE_DRAINING,
    {
        self.evict_frame(frame)
    }

    /// Evict a published frame (`Published -> Draining`), preserving sibling
    /// host, device, NVMe, and RDMA invariants.
    pub fn evict_frame(&mut self, frame: FrameId) -> (r: BackendResult<()>)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).peers_spec() == old(self).peers_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            final(self).core_spec().node_id_spec() == old(self).core_spec().node_id_spec(),
            final(self).core_spec().instance_id() == old(self).core_spec().instance_id(),
            final(self).core_spec().tiers_spec() == old(self).core_spec().tiers_spec(),
            old(self).core_spec().spec_spec()@.versions_monotonic(
                final(self).core_spec().spec_spec()@,
            ),
            r.is_ok() ==> final(self).core_spec().frames_spec().meta(frame).state == STATE_DRAINING,
    {
        hide(CacheCore::well_formed);
        self.core.check_published_frame(frame)?;
        let ghost before = self.core;
        let res = self.core.evict_frame(frame);
        proof {
            lemma_core_wf_facts(&before);
            lemma_core_wf_facts(&self.core);
            assert(core_transition(&before, &self.core, CoreFootprint::preserve_all(None, None)))
                by {
                reveal(core_transition);
            }
            Self::lemma_preserve_siblings(
                &before,
                &self.core,
                CoreFootprint::preserve_all(None, None),
                &self.hosts,
                &self.host_ctx,
                &self.devices,
                &self.nvme,
                &self.peers,
            );
            assert(self.core.has_version_registry() ==> self.core.all_versions_bound()) by {
                reveal(CacheCore::well_formed);
            }
            #[cfg(feature = "rdma")]
            if self.peers@.len() > 0 {
                assert(self.core.all_versions_bound()) by {
                    reveal(CacheCore::well_formed);
                }
            }
        }
        res
    }

    pub fn reclaim(&mut self, tier: TierId, budget: usize) -> (r: BackendResult<usize>)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).peers_spec() == old(self).peers_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            final(self).core_spec().spec_spec() == old(self).core_spec().spec_spec(),
            r matches Ok(reclaimed) ==> reclaimed <= budget,
    {
        self.reclaim_draining(tier, budget)
    }

    /// Reclaim up to `budget` retired draining frames on `tier`.
    pub fn reclaim_draining(&mut self, tier: TierId, budget: usize) -> (r: BackendResult<usize>)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).peers_spec() == old(self).peers_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            final(self).core_spec().spec_spec() == old(self).core_spec().spec_spec(),
            r matches Ok(reclaimed) ==> reclaimed <= budget,
    {
        hide(CacheCore::well_formed);
        if tier.as_index() >= self.core.tier_count() {
            return Err(CoreError::InvalidArgument);
        }
        let ghost before = self.core;
        let reclaimed = self.core.reclaim_draining(tier, budget);
        proof {
            lemma_core_transition_no_event(&before, &self.core, None, None);
            Self::lemma_preserve_siblings(
                &before,
                &self.core,
                CoreFootprint::preserve_all(None, None),
                &self.hosts,
                &self.host_ctx,
                &self.devices,
                &self.nvme,
                &self.peers,
            );
            assert(self.core.has_version_registry() ==> self.core.all_versions_bound()) by {
                reveal(FrameTable::same_directory);
            }
            #[cfg(feature = "rdma")]
            if self.peers@.len() > 0 {
                assert(self.core.all_versions_bound()) by {
                    reveal(FrameTable::same_directory);
                }
            }
        }
        Ok(reclaimed)
    }

    /// Reclaim retired draining frames across every registered tier.
    pub fn reclaim_all_draining(&mut self) -> (total: usize)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).peers_spec() == old(self).peers_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            final(self).core_spec().node_id_spec() == old(self).core_spec().node_id_spec(),
            final(self).core_spec().instance_id() == old(self).core_spec().instance_id(),
            final(self).core_spec().tiers_spec() == old(self).core_spec().tiers_spec(),
            final(self).core_spec().spec_spec() == old(self).core_spec().spec_spec(),
    {
        hide(CacheCore::well_formed);
        let ghost before = self.core;
        let total = self.core.reclaim_all_draining();
        proof {
            lemma_core_transition_no_event(&before, &self.core, None, None);
            Self::lemma_preserve_siblings(
                &before,
                &self.core,
                CoreFootprint::preserve_all(None, None),
                &self.hosts,
                &self.host_ctx,
                &self.devices,
                &self.nvme,
                &self.peers,
            );
            assert(self.core.has_version_registry() ==> self.core.all_versions_bound()) by {
                reveal(FrameTable::same_directory);
            }
            #[cfg(feature = "rdma")]
            if self.peers@.len() > 0 {
                assert(self.core.all_versions_bound()) by {
                    reveal(FrameTable::same_directory);
                }
            }
        }
        total
    }

    /// Acquire a zero-copy `'static` local read lease on a published Host-DRAM frame
    /// in the default/first host arena matching `key`.
    pub fn get_lease_host(
        &mut self,
        Tracked(instance): Tracked<&TransferInstance>,
        Tracked(shares): Tracked<&mut ShareSource>,
        key: ObjectKey,
    ) -> (r: BackendResult<Option<HostLease>>)
        requires
            old(self).well_formed(),
            instance.id() == old(self).core_spec().instance_id(),
            old(shares).well_formed(),
            old(shares).id() == old(self).core_spec().instance_id(),
            old(shares).node() == old(self).core_spec().node(),
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).core_spec().spec_spec() == old(self).core_spec().spec_spec(),
            final(shares).well_formed(),
            final(shares).id() == old(shares).id(),
            final(shares).node() == old(shares).node(),
            r matches Ok(Some(lease)) ==> {
                &&& lease.slice.well_formed()
                &&& lease.slice.instance_id() == final(self).core_spec().instance_id()
                &&& lease.slice.slot_ref() == final(self).core_spec().frames_spec().frame(
                    lease.handle.frame_spec(),
                ).slot
                &&& final(self).core_spec().active_lease_matches(lease.handle)
                &&& !final(self).core_spec().active_leases_spec()[lease.handle.slot_spec() as int]->Some_0.internal
                &&& lease.cap@.is_cooperative()
                &&& lease.cap@.instance_id() == final(self).core_spec().instance_id()
                &&& lease.cap@.loc() == lease.slice.slot_ref().loc
                &&& lease.cap@.share()
                    == final(self).core_spec().active_leases_spec()[lease.handle.slot_spec() as int]->Some_0.share@
                &&& read_admitted(lease.cap@.frontier(), final(self).core_spec().citations())
                &&& lease.cap@.frontier().readers.is_empty()
                &&& final(self).core_spec().frames_spec().returned_reads(
                    lease.handle.frame_spec(),
                    lease.cap@,
                    Ticket::NONE,
                    final(self).core_spec().kernel_view(),
                )
            },
    {
        if self.hosts.is_empty() {
            return Err(CoreError::UnsupportedTier);
        }
        let arena = self.hosts[0].arena_id();
        self.get_lease_host_in_arena(Tracked(instance), Tracked(shares), arena, key)
    }

    /// Acquire a zero-copy `'static` local read lease on a published Host-DRAM frame
    /// in `arena`.
    pub fn get_lease_host_in_arena(
        &mut self,
        Tracked(instance): Tracked<&TransferInstance>,
        Tracked(shares): Tracked<&mut ShareSource>,
        arena: ArenaId,
        key: ObjectKey,
    ) -> (r: BackendResult<Option<HostLease>>)
        requires
            old(self).well_formed(),
            instance.id() == old(self).core_spec().instance_id(),
            old(shares).well_formed(),
            old(shares).id() == old(self).core_spec().instance_id(),
            old(shares).node() == old(self).core_spec().node(),
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).core_spec().spec_spec() == old(self).core_spec().spec_spec(),
            final(shares).well_formed(),
            final(shares).id() == old(shares).id(),
            final(shares).node() == old(shares).node(),
            r matches Ok(Some(lease)) ==> {
                &&& lease.slice.well_formed()
                &&& lease.slice.instance_id() == final(self).core_spec().instance_id()
                &&& lease.slice.slot_ref() == final(self).core_spec().frames_spec().frame(
                    lease.handle.frame_spec(),
                ).slot
                &&& final(self).core_spec().active_lease_matches(lease.handle)
                &&& !final(self).core_spec().active_leases_spec()[lease.handle.slot_spec() as int]->Some_0.internal
                &&& lease.cap@.is_cooperative()
                &&& lease.cap@.instance_id() == final(self).core_spec().instance_id()
                &&& lease.cap@.loc() == lease.slice.slot_ref().loc
                &&& lease.cap@.share()
                    == final(self).core_spec().active_leases_spec()[lease.handle.slot_spec() as int]->Some_0.share@
                &&& read_admitted(lease.cap@.frontier(), final(self).core_spec().citations())
                &&& lease.cap@.frontier().readers.is_empty()
                &&& final(self).core_spec().frames_spec().returned_reads(
                    lease.handle.frame_spec(),
                    lease.cap@,
                    Ticket::NONE,
                    final(self).core_spec().kernel_view(),
                )
            },
    {
        hide(CacheCore::well_formed);
        let Some(hi) = self.host_index_for_arena(arena) else {
            return Err(CoreError::UnsupportedTier);
        };
        let host_tier = self.hosts[hi].tier_id();
        let Some((frame, _ver)) = self.core.lookup_tier(key, host_tier) else {
            return Ok(None);
        };
        let ghost before = self.core;
        let (handle, version, _cert, cap) = self.core.acquire_local_lease(
            frame,
            false,
            Tracked(shares),
            Tracked(instance),
        )?;
        proof {
            lemma_core_transition_no_event(&before, &self.core, None, None);
            Self::lemma_preserve_siblings(
                &before,
                &self.core,
                CoreFootprint::preserve_all(None, None),
                &self.hosts,
                &self.host_ctx,
                &self.devices,
                &self.nvme,
                &self.peers,
            );
            assert(self.core.has_version_registry() ==> self.core.all_versions_bound()) by {
                reveal(FrameTable::same_directory);
            }
            #[cfg(feature = "rdma")]
            if self.peers@.len() > 0 {
                assert(self.core.all_versions_bound()) by {
                    reveal(FrameTable::same_directory);
                }
            }
            lemma_slab_owns_tier_frame(
                &self.core,
                self.hosts[hi as int].tier,
                self.hosts[hi as int].first_frame,
                self.hosts[hi as int].num_frames,
                self.hosts[hi as int].buffer.space(),
                frame,
            );
            lemma_slab_frame_slot(
                &self.core,
                self.hosts[hi as int].tier,
                self.hosts[hi as int].first_frame,
                self.hosts[hi as int].num_frames,
                self.hosts[hi as int].buffer.space(),
                frame,
            );
        }
        let slot_index = self.hosts[hi].slot_index_of(frame);
        let frame_size = self.core.registered_tier_frame_size(host_tier);
        let slice = self.hosts[hi].frame_slice_owned(frame);
        let host_addr = slice.addr();
        Ok(
            Some(
                HostLease { handle, version, arena, slot_index, host_addr, frame_size, slice, cap },
            ),
        )
    }

    /// Acquire a zero-copy local read lease on a published GPU-VRAM frame.
    pub fn get_lease_gpu(
        &mut self,
        Tracked(instance): Tracked<&TransferInstance>,
        Tracked(shares): Tracked<&mut ShareSource>,
        key: ObjectKey,
    ) -> (r: BackendResult<Option<GpuLease>>)
        requires
            old(self).well_formed(),
            instance.id() == old(self).core_spec().instance_id(),
            old(shares).well_formed(),
            old(shares).id() == old(self).core_spec().instance_id(),
            old(shares).node() == old(self).core_spec().node(),
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).core_spec().spec_spec() == old(self).core_spec().spec_spec(),
            final(shares).well_formed(),
            final(shares).id() == old(shares).id(),
            final(shares).node() == old(shares).node(),
    {
        if self.devices.is_empty() {
            return Err(CoreError::UnsupportedTier);
        }
        let arena = self.devices[0].device_arena_id();
        self.get_lease_gpu_in_arena(Tracked(instance), Tracked(shares), arena, key)
    }

    /// Acquire a zero-copy local read lease on a published GPU-VRAM frame in `arena`.
    pub fn get_lease_gpu_in_arena(
        &mut self,
        Tracked(instance): Tracked<&TransferInstance>,
        Tracked(shares): Tracked<&mut ShareSource>,
        arena: ArenaId,
        key: ObjectKey,
    ) -> (r: BackendResult<Option<GpuLease>>)
        requires
            old(self).well_formed(),
            instance.id() == old(self).core_spec().instance_id(),
            old(shares).well_formed(),
            old(shares).id() == old(self).core_spec().instance_id(),
            old(shares).node() == old(self).core_spec().node(),
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).core_spec().spec_spec() == old(self).core_spec().spec_spec(),
            final(shares).well_formed(),
            final(shares).id() == old(shares).id(),
            final(shares).node() == old(shares).node(),
            r matches Ok(Some(lease)) ==> {
                &&& lease.handle.frame_spec() == lease.frame
                &&& final(self).core_spec().active_lease_matches(lease.handle)
                &&& !final(self).core_spec().active_leases_spec()[lease.handle.slot_spec() as int]->Some_0.internal
                &&& lease.cap@.is_cooperative()
                &&& lease.cap@.instance_id() == final(self).core_spec().instance_id()
                &&& lease.cap@.loc() == final(self).core_spec().frames_spec().frame(
                    lease.frame,
                ).slot.loc
                &&& lease.cap@.share()
                    == final(self).core_spec().active_leases_spec()[lease.handle.slot_spec() as int]->Some_0.share@
                &&& read_admitted(lease.cap@.frontier(), final(self).core_spec().citations())
                &&& lease.cap@.frontier().readers.is_empty()
                &&& final(self).core_spec().frames_spec().returned_reads(
                    lease.frame,
                    lease.cap@,
                    Ticket::NONE,
                    final(self).core_spec().kernel_view(),
                )
            },
    {
        hide(CacheCore::well_formed);
        let Some(di) = self.device_index_for_arena(arena) else {
            return Err(CoreError::UnsupportedTier);
        };
        let gpu_tier = self.devices[di].device_tier_id();
        let Some((frame, _ver)) = self.core.lookup_tier(key, gpu_tier) else {
            return Ok(None);
        };
        let ghost before = self.core;
        let (handle, version, _cert, cap) = self.core.acquire_local_lease(
            frame,
            false,
            Tracked(shares),
            Tracked(instance),
        )?;
        proof {
            lemma_core_transition_no_event(&before, &self.core, None, None);
            Self::lemma_preserve_siblings(
                &before,
                &self.core,
                CoreFootprint::preserve_all(None, None),
                &self.hosts,
                &self.host_ctx,
                &self.devices,
                &self.nvme,
                &self.peers,
            );
            assert(self.core.has_version_registry() ==> self.core.all_versions_bound()) by {
                reveal(FrameTable::same_directory);
            }
            #[cfg(feature = "rdma")]
            if self.peers@.len() > 0 {
                assert(self.core.all_versions_bound()) by {
                    reveal(FrameTable::same_directory);
                }
            }
            self.devices[di as int].lemma_device_layout(&self.core);
            lemma_slab_owns_tier_frame(
                &self.core,
                self.devices[di as int].device_tier_spec(),
                self.devices[di as int].device_first_frame_spec(),
                self.devices[di as int].device_num_frames_spec(),
                self.devices[di as int].buffer_spec().reg_space(),
                frame,
            );
            self.devices[di as int].lemma_frame_ownership(frame);
        }
        let sync_point = self.devices[di].frame_sync_point(frame);
        Ok(Some(GpuLease { handle, version, frame, sync_point, cap }))
    }

    /// Release a caller-owned (`!internal`) local read lease, recording its
    /// optional trailing `read_ticket` for Observed Reclamation.
    pub fn release_lease(
        &mut self,
        Tracked(instance): Tracked<&TransferInstance>,
        handle: ReadLeaseHandle,
        Tracked(cap): Tracked<ShareCap>,
        read_ticket: Ticket,
    ) -> (r: BackendResult<()>)
        requires
            old(self).well_formed(),
            instance.id() == old(self).core_spec().instance_id(),
            old(self).core_spec().active_lease_matches(handle) ==> {
                let share = old(
                    self,
                ).core_spec().active_leases_spec()[handle.slot_spec() as int]->Some_0.share@;
                &&& cap.share() == share
                &&& old(self).core_spec().frames_spec().returned_reads(
                    handle.frame_spec(),
                    cap,
                    read_ticket,
                    old(self).core_spec().kernel_view(),
                )
            },
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).core_spec().spec_spec() == old(self).core_spec().spec_spec(),
    {
        hide(CacheCore::well_formed);
        if handle.core_id() != self.core.runtime_id() || handle.frame().0 as usize
            >= self.core.frame_count() {
            return Err(CoreError::InvalidArgument);
        }
        proof {
            lemma_core_wf_facts(&self.core);
        }
        if !self.core.timelines().contains_ticket(read_ticket) {
            return Err(CoreError::InvalidArgument);
        }
        let idx = handle.slot() as usize;
        if idx >= self.core.local_leases().len() {
            return Err(CoreError::InvalidArgument);
        }
        let is_internal = match &self.core.local_leases()[idx] {
            Some(lease) => lease.internal,
            None => false,
        };
        if is_internal {
            return Err(CoreError::WouldConflict);
        }
        let ghost before = self.core;
        let res = self.core.release_local_lease(
            handle,
            Tracked(cap),
            read_ticket,
            Tracked(instance),
        );
        proof {
            let f = handle.frame_spec();
            let fp = CoreFootprint {
                touched_in_flight_frames: ISet::empty().insert(f),
                ..CoreFootprint::preserve_all(None, None)
            };
            lemma_core_wf_facts(&before);
            lemma_core_wf_facts(&self.core);
            assert(core_transition(&before, &self.core, fp)) by {
                reveal(core_transition);
                reveal(FrameTable::same_directory);
                reveal(FrameTable::preserves_in_flight);
            }
            if res.is_ok() {
                Self::lemma_preserve_siblings_after_read_pin(
                    &before,
                    &self.core,
                    f,
                    &self.hosts,
                    &self.host_ctx,
                    &self.devices,
                    &self.nvme,
                    &self.peers,
                );
            } else {
                assert(self.core == before);
            }
            assert(self.core.has_version_registry() ==> self.core.all_versions_bound()) by {
                reveal(FrameTable::same_directory);
            }
            #[cfg(feature = "rdma")]
            if self.peers@.len() > 0 {
                assert(self.core.all_versions_bound()) by {
                    reveal(FrameTable::same_directory);
                }
            }
        }
        res
    }

    /// Non-blockingly poll all device timelines for completed async GPU writes.
    pub(super) fn poll_one_device(
        &mut self,
        di: usize,
        Tracked(instance): Tracked<&TransferInstance>,
    ) -> (r: Result<DevicePollReport, (CoreError, DevicePollReport)>)
        requires
            old(self).well_formed(),
            di < old(self).devices_spec().len(),
            instance.id() == old(self).core_spec().instance_id(),
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec().len() == old(self).devices_spec().len(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).peers_spec() == old(self).peers_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            final(self).core_spec().node_id_spec() == old(self).core_spec().node_id_spec(),
            final(self).core_spec().instance_id() == old(self).core_spec().instance_id(),
            final(self).core_spec().tiers_spec() == old(self).core_spec().tiers_spec(),
            old(self).core_spec().spec_spec()@.versions_monotonic(
                final(self).core_spec().spec_spec()@,
            ),
    {
        hide(CacheCore::well_formed);
        let ghost iter_core = self.core;
        let ghost old_devices = self.devices@;
        let ghost before_bindings = self.pending_device_bindings@;
        let mut dev = self.devices.remove(di);
        let ghost before_dev = dev;
        proof {
            Self::lemma_version_registry_enabled_iff(&self.core);
        }
        let res = if self.core.version_registry_enabled() {
            dev.poll_completions_with_bindings(
                &mut self.core,
                Tracked(instance),
                Tracked(self.pending_device_bindings.borrow_mut()),
            )
        } else {
            dev.poll_completions(&mut self.core, Tracked(instance))
        };
        proof {
            Self::lemma_device_poll_siblings(
                old_devices,
                &self.devices,
                &before_dev,
                &dev,
                di as int,
                &iter_core,
                &self.core,
                &self.hosts,
                &self.host_ctx,
                &self.nvme,
                &self.peers,
                before_bindings,
                self.pending_device_bindings@,
            );
        }
        self.devices.insert(di, dev);
        proof {
            assert(self.devices@.len() == old_devices.len());
            assert forall|j: int| 0 <= j < self.devices@.len() && j != di as int implies (
            #[trigger] self.devices@[j]) == old_devices[j] by {}
            assert forall|a: int| 0 <= a < self.arenas@.len() implies ((
            #[trigger] self.arenas@[a]).gpu_tier matches Some(t) ==> exists|d: int|
                0 <= d < self.devices@.len() && (#[trigger] self.devices@[d]).device_tier_spec()
                    == t && self.devices@[d].device_arena_spec() == self.arenas@[a].id
                    && self.core.frames_spec().tier_frame_size(t)
                    == self.arenas@[a].block_size) by {
                if let Some(t) = self.arenas@[a].gpu_tier {
                    let d = choose|d: int|
                        0 <= d < old_devices.len() && (#[trigger] old_devices[d]).device_tier_spec()
                            == t && old_devices[d].device_arena_spec() == self.arenas@[a].id
                            && iter_core.frames_spec().tier_frame_size(t)
                            == self.arenas@[a].block_size;
                    assert(self.devices@[d].device_tier_spec() == t);
                    assert(self.devices@[d].device_arena_spec() == self.arenas@[a].id);
                    assert(self.core.frames_spec().tier_frame_sizes_spec()
                        == iter_core.frames_spec().tier_frame_sizes_spec()) by {
                        reveal(core_transition);
                    }
                }
            }
        }
        res
    }

    pub(super) fn sync_one_device(
        &mut self,
        di: usize,
        Tracked(instance): Tracked<&TransferInstance>,
    ) -> (r: BackendResult<DevicePollReport>)
        requires
            old(self).well_formed(),
            di < old(self).devices_spec().len(),
            instance.id() == old(self).core_spec().instance_id(),
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec().len() == old(self).devices_spec().len(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).peers_spec() == old(self).peers_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            final(self).core_spec().node_id_spec() == old(self).core_spec().node_id_spec(),
            final(self).core_spec().instance_id() == old(self).core_spec().instance_id(),
            final(self).core_spec().tiers_spec() == old(self).core_spec().tiers_spec(),
            old(self).core_spec().spec_spec()@.versions_monotonic(
                final(self).core_spec().spec_spec()@,
            ),
    {
        hide(CacheCore::well_formed);
        let ghost iter_core = self.core;
        let ghost old_devices = self.devices@;
        let ghost before_bindings = self.pending_device_bindings@;
        let mut dev = self.devices.remove(di);
        let ghost before_dev = dev;
        proof {
            Self::lemma_version_registry_enabled_iff(&self.core);
        }
        let res = if self.core.version_registry_enabled() {
            dev.synchronize_device_with_bindings(
                &mut self.core,
                Tracked(instance),
                Tracked(self.pending_device_bindings.borrow_mut()),
            )
        } else {
            dev.synchronize_device(&mut self.core, Tracked(instance))
        };
        proof {
            Self::lemma_device_poll_siblings(
                old_devices,
                &self.devices,
                &before_dev,
                &dev,
                di as int,
                &iter_core,
                &self.core,
                &self.hosts,
                &self.host_ctx,
                &self.nvme,
                &self.peers,
                before_bindings,
                self.pending_device_bindings@,
            );
        }
        self.devices.insert(di, dev);
        proof {
            assert(self.devices@.len() == old_devices.len());
            assert forall|j: int| 0 <= j < self.devices@.len() && j != di as int implies (
            #[trigger] self.devices@[j]) == old_devices[j] by {}
            assert forall|a: int| 0 <= a < self.arenas@.len() implies ((
            #[trigger] self.arenas@[a]).gpu_tier matches Some(t) ==> exists|d: int|
                0 <= d < self.devices@.len() && (#[trigger] self.devices@[d]).device_tier_spec()
                    == t && self.devices@[d].device_arena_spec() == self.arenas@[a].id
                    && self.core.frames_spec().tier_frame_size(t)
                    == self.arenas@[a].block_size) by {
                if let Some(t) = self.arenas@[a].gpu_tier {
                    let d = choose|d: int|
                        0 <= d < old_devices.len() && (#[trigger] old_devices[d]).device_tier_spec()
                            == t && old_devices[d].device_arena_spec() == self.arenas@[a].id
                            && iter_core.frames_spec().tier_frame_size(t)
                            == self.arenas@[a].block_size;
                    assert(self.devices@[d].device_tier_spec() == t);
                    assert(self.devices@[d].device_arena_spec() == self.arenas@[a].id);
                    assert(self.core.frames_spec().tier_frame_sizes_spec()
                        == iter_core.frames_spec().tier_frame_sizes_spec()) by {
                        reveal(core_transition);
                    }
                }
            }
        }
        res
    }

    #[cfg(feature = "nvme")]
    pub(super) proof fn lemma_nvme_reinsert_poll(
        before_core: &CacheCore,
        after_core: &CacheCore,
        old_nvme: &NvmeStorage,
        new_nvme: &NvmeStorage,
        ni: int,
        hosts: &Vec<HostBackend>,
        devices: &Vec<D>,
        peers: &PeerStorage<T>,
        arenas: &Vec<ArenaMeta>,
    )
        requires
            0 <= ni < old_nvme@.len(),
            new_nvme@.len() == old_nvme@.len(),
            forall|j: int|
                0 <= j < new_nvme@.len() && j != ni ==> (#[trigger] new_nvme@[j]) == old_nvme@[j],
            new_nvme@[ni].well_formed(after_core),
            new_nvme@[ni].tier_spec() == old_nvme@[ni].tier_spec(),
            new_nvme@[ni].arena_spec() == old_nvme@[ni].arena_spec(),
            new_nvme@[ni].timeline_spec() == old_nvme@[ni].timeline_spec(),
            new_nvme@[ni].first_frame_spec() == old_nvme@[ni].first_frame_spec(),
            new_nvme@[ni].num_frames_spec() == old_nvme@[ni].num_frames_spec(),
            new_nvme@[ni].pending_from(&old_nvme@[ni]),
            forall|j: int|
                0 <= j < new_nvme@.len() && j != ni ==> (#[trigger] new_nvme@[j]).well_formed(
                    after_core,
                ),
            nvme_compatible(old_nvme, before_core, hosts@, devices@),
            peer_storage_well_formed(peers, before_core, hosts@, devices@, old_nvme),
            #[cfg(feature = "rdma")]
            forall|p: int|
                0 <= p < peers@.len() ==> (#[trigger] peers@[p]).well_formed(after_core),
            arenas_well_formed(arenas@, before_core, hosts@, devices@, old_nvme),
            after_core.frames_spec().tier_frame_sizes_spec()
                == before_core.frames_spec().tier_frame_sizes_spec(),
        ensures
            nvme_same_config(old_nvme, new_nvme),
            nvme_compatible(new_nvme, after_core, hosts@, devices@),
            peer_storage_well_formed(peers, after_core, hosts@, devices@, new_nvme),
            arenas_well_formed(arenas@, after_core, hosts@, devices@, new_nvme),
    {
        assert(nvme_pairwise_disjoint(new_nvme@)) by {
            assert forall|i: int, j: int| 0 <= i < j < new_nvme@.len() implies nvme_pair_disjoint(
                #[trigger] &new_nvme@[i],
                #[trigger] &new_nvme@[j],
            ) by {
                assert(nvme_pair_disjoint(&old_nvme@[i], &old_nvme@[j]));
                assert forall|ka: int, kb: int|
                    0 <= ka < new_nvme@[i].pending_transfers_spec().len() && 0 <= kb
                        < new_nvme@[j].pending_transfers_spec().len() implies match (#[trigger]
                    new_nvme@[i].pending_transfers_spec()[ka],
                    #[trigger] new_nvme@[j].pending_transfers_spec()[kb],
                ) {
                    (Some(op_a), Some(op_b)) => op_a.hop.dst_frame != op_b.hop.dst_frame
                        && op_a.hop.src_lease.slot_spec() != op_b.hop.src_lease.slot_spec(),
                    _ => true,
                } by {
                    if new_nvme@[i].pending_transfers_spec()[ka].is_some() {
                        assert(new_nvme@[i].pending_transfers_spec()[ka]
                            == old_nvme@[i].pending_transfers_spec()[ka]);
                    }
                    if new_nvme@[j].pending_transfers_spec()[kb].is_some() {
                        assert(new_nvme@[j].pending_transfers_spec()[kb]
                            == old_nvme@[j].pending_transfers_spec()[kb]);
                    }
                }
            }
        }
        #[cfg(feature = "rdma")]
        {
            assert forall|p: int| 0 <= p < peers@.len() implies nvme_peer_pulls_disjoint(
                new_nvme,
                (#[trigger] peers@[p]).pending_pulls@,
            ) by {
                let pulls = peers@[p].pending_pulls@;
                assert forall|n: int, k: int, j: int|
                    0 <= n < new_nvme@.len() && 0 <= k < new_nvme@[n].pending_transfers_spec().len()
                        && 0 <= j < pulls.len() implies ((
                #[trigger] new_nvme@[n].pending_transfers_spec()[k]) matches Some(op)
                    ==> op.hop.dst_frame != (#[trigger] pulls[j]).pull.handle.frame) by {
                    if new_nvme@[n].pending_transfers_spec()[k].is_some() {
                        assert(new_nvme@[n].pending_transfers_spec()[k]
                            == old_nvme@[n].pending_transfers_spec()[k]);
                    }
                }
            }
        }
        assert forall|a: int| 0 <= a < arenas@.len() implies ((
        #[trigger] arenas@[a]).nvme_tier matches Some(t) ==> exists|n: int|
            0 <= n < new_nvme@.len() && (#[trigger] new_nvme@[n]).tier_spec() == t
                && new_nvme@[n].arena_spec() == arenas@[a].id
                && after_core.frames_spec().tier_frame_size(t) == arenas@[a].block_size) by {
            if let Some(t) = arenas@[a].nvme_tier {
                let n = choose|n: int|
                    0 <= n < old_nvme@.len() && (#[trigger] old_nvme@[n]).tier_spec() == t
                        && old_nvme@[n].arena_spec() == arenas@[a].id
                        && before_core.frames_spec().tier_frame_size(t) == arenas@[a].block_size;
                assert(new_nvme@[n].tier_spec() == t);
                assert(new_nvme@[n].arena_spec() == arenas@[a].id);
            }
        }
    }

    #[cfg(feature = "nvme")]
    pub(super) proof fn lemma_nvme_reinsert_stage(
        before_core: &CacheCore,
        after_core: &CacheCore,
        old_nvme: &NvmeStorage,
        new_nvme: &NvmeStorage,
        ni: int,
        hosts: &Vec<HostBackend>,
        devices: &Vec<D>,
        peers: &PeerStorage<T>,
        arenas: &Vec<ArenaMeta>,
    )
        requires
            before_core.well_formed(),
            0 <= ni < old_nvme@.len(),
            new_nvme@.len() == old_nvme@.len(),
            forall|j: int|
                0 <= j < new_nvme@.len() && j != ni ==> (#[trigger] new_nvme@[j]) == old_nvme@[j],
            new_nvme@[ni].well_formed(after_core),
            new_nvme@[ni].tier_spec() == old_nvme@[ni].tier_spec(),
            new_nvme@[ni].arena_spec() == old_nvme@[ni].arena_spec(),
            new_nvme@[ni].timeline_spec() == old_nvme@[ni].timeline_spec(),
            new_nvme@[ni].first_frame_spec() == old_nvme@[ni].first_frame_spec(),
            new_nvme@[ni].num_frames_spec() == old_nvme@[ni].num_frames_spec(),
            new_nvme@[ni].pending_transfers_spec().len()
                == old_nvme@[ni].pending_transfers_spec().len(),
            forall|k: int|
                0 <= k < new_nvme@[ni].pending_transfers_spec().len() ==> (
                #[trigger] new_nvme@[ni].pending_transfers_spec()[k]
                    == old_nvme@[ni].pending_transfers_spec()[k] || (
                new_nvme@[ni].pending_transfers_spec()[k] matches Some(op)
                    && !FrameTable::is_in_flight_state(
                    before_core.frames_spec().meta(op.hop.dst_frame).state,
                ) && (op.hop.src_lease.slot_spec() as usize)
                    < before_core.active_leases_spec().len()
                    && before_core.active_leases_spec()[op.hop.src_lease.slot_spec() as int].is_none())),
            forall|j: int|
                0 <= j < new_nvme@.len() && j != ni ==> (#[trigger] new_nvme@[j]).well_formed(
                    after_core,
                ),
            nvme_compatible(old_nvme, before_core, hosts@, devices@),
            peer_storage_well_formed(peers, before_core, hosts@, devices@, old_nvme),
            #[cfg(feature = "rdma")]
            forall|p: int|
                0 <= p < peers@.len() ==> (#[trigger] peers@[p]).well_formed(after_core),
            arenas_well_formed(arenas@, before_core, hosts@, devices@, old_nvme),
            after_core.frames_spec().tier_frame_sizes_spec()
                == before_core.frames_spec().tier_frame_sizes_spec(),
        ensures
            nvme_same_config(old_nvme, new_nvme),
            nvme_compatible(new_nvme, after_core, hosts@, devices@),
            peer_storage_well_formed(peers, after_core, hosts@, devices@, new_nvme),
            arenas_well_formed(arenas@, after_core, hosts@, devices@, new_nvme),
    {
        assert(nvme_pairwise_disjoint(new_nvme@)) by {
            assert forall|i: int, j: int| 0 <= i < j < new_nvme@.len() implies nvme_pair_disjoint(
                #[trigger] &new_nvme@[i],
                #[trigger] &new_nvme@[j],
            ) by {
                assert(nvme_pair_disjoint(&old_nvme@[i], &old_nvme@[j]));
                assert forall|ka: int, kb: int|
                    0 <= ka < new_nvme@[i].pending_transfers_spec().len() && 0 <= kb
                        < new_nvme@[j].pending_transfers_spec().len() implies match (#[trigger]
                    new_nvme@[i].pending_transfers_spec()[ka],
                    #[trigger] new_nvme@[j].pending_transfers_spec()[kb],
                ) {
                    (Some(op_a), Some(op_b)) => op_a.hop.dst_frame != op_b.hop.dst_frame
                        && op_a.hop.src_lease.slot_spec() != op_b.hop.src_lease.slot_spec(),
                    _ => true,
                } by {
                    if let (Some(_op_a), Some(_op_b)) = (
                        new_nvme@[i].pending_transfers_spec()[ka],
                        new_nvme@[j].pending_transfers_spec()[kb],
                    ) {
                        if i == ni && new_nvme@[i].pending_transfers_spec()[ka]
                            != old_nvme@[i].pending_transfers_spec()[ka] {
                            nvme_storage::lemma_nvme_op_valid_facts(&old_nvme@[j], before_core, kb);
                        } else if j == ni && new_nvme@[j].pending_transfers_spec()[kb]
                            != old_nvme@[j].pending_transfers_spec()[kb] {
                            nvme_storage::lemma_nvme_op_valid_facts(&old_nvme@[i], before_core, ka);
                        }
                    }
                }
            }
        }
        #[cfg(feature = "rdma")]
        {
            assert forall|p: int| 0 <= p < peers@.len() implies nvme_peer_pulls_disjoint(
                new_nvme,
                (#[trigger] peers@[p]).pending_pulls@,
            ) by {
                let pulls = peers@[p].pending_pulls@;
                assert forall|n: int, k: int, j: int|
                    0 <= n < new_nvme@.len() && 0 <= k < new_nvme@[n].pending_transfers_spec().len()
                        && 0 <= j < pulls.len() implies ((
                #[trigger] new_nvme@[n].pending_transfers_spec()[k]) matches Some(op)
                    ==> op.hop.dst_frame != (#[trigger] pulls[j]).pull.handle.frame) by {
                    if let Some(_op) = new_nvme@[n].pending_transfers_spec()[k] {
                        if n == ni && new_nvme@[n].pending_transfers_spec()[k]
                            != old_nvme@[n].pending_transfers_spec()[k] {
                            crate::backends::rdma::peer::lemma_pending_pull_frame_is_sealing(
                                &peers@[p],
                                before_core,
                                j,
                            );
                        } else {
                            assert(new_nvme@[n].pending_transfers_spec()[k]
                                == old_nvme@[n].pending_transfers_spec()[k]);
                        }
                    }
                }
            }
        }
        assert forall|a: int| 0 <= a < arenas@.len() implies ((
        #[trigger] arenas@[a]).nvme_tier matches Some(t) ==> exists|n: int|
            0 <= n < new_nvme@.len() && (#[trigger] new_nvme@[n]).tier_spec() == t
                && new_nvme@[n].arena_spec() == arenas@[a].id
                && after_core.frames_spec().tier_frame_size(t) == arenas@[a].block_size) by {
            if let Some(t) = arenas@[a].nvme_tier {
                let n = choose|n: int|
                    0 <= n < old_nvme@.len() && (#[trigger] old_nvme@[n]).tier_spec() == t
                        && old_nvme@[n].arena_spec() == arenas@[a].id
                        && before_core.frames_spec().tier_frame_size(t) == arenas@[a].block_size;
                assert(new_nvme@[n].tier_spec() == t);
                assert(new_nvme@[n].arena_spec() == arenas@[a].id);
            }
        }
    }

    #[cfg(feature = "nvme")]
    pub(super) fn poll_one_nvme_up_to(
        &mut self,
        ni: usize,
        Tracked(instance): Tracked<&TransferInstance>,
        budget: usize,
    ) -> (r: Result<NvmeProgress, (CoreError, NvmeProgress)>)
        requires
            old(self).well_formed(),
            ni < old(self).nvme_spec()@.len(),
            instance.id() == old(self).core_spec().instance_id(),
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).peers_spec() == old(self).peers_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            nvme_same_config(&old(self).nvme_spec(), &final(self).nvme_spec()),
            final(self).core_spec().node_id_spec() == old(self).core_spec().node_id_spec(),
            final(self).core_spec().instance_id() == old(self).core_spec().instance_id(),
            final(self).core_spec().tiers_spec() == old(self).core_spec().tiers_spec(),
            old(self).core_spec().spec_spec()@.versions_monotonic(
                final(self).core_spec().spec_spec()@,
            ),
            r matches Ok(p) ==> p.completed + p.failed <= budget,
    {
        hide(CacheCore::well_formed);
        let ghost iter_core = self.core;
        let ghost old_nvme = self.nvme;
        let mut nvme = self.nvme.remove(ni);
        let ghost before_nvme = nvme;
        let res = nvme.poll_completions_up_to(&mut self.core, Tracked(instance), budget);
        proof {
            Self::lemma_nvme_poll_siblings(
                &old_nvme,
                &self.nvme,
                &before_nvme,
                &nvme,
                ni as int,
                &iter_core,
                &self.core,
                &self.hosts,
                &self.host_ctx,
                &self.devices,
                &self.peers,
                self.pending_device_bindings@,
            );
            if self.core.has_version_registry() {
                assert(self.core.all_versions_bound()) by {
                    reveal(core_transition);
                    assert forall|v: VersionId| #[trigger]
                        self.core.frames_spec().versions_spec()@.contains_key(
                            v,
                        ) implies self.core.has_version_binding(v) by {
                        assert(iter_core.frames_spec().versions_spec()@.contains_key(v));
                    }
                }
            }
            assert(self.core.frames_spec().tier_frame_sizes_spec()
                == iter_core.frames_spec().tier_frame_sizes_spec()) by {
                reveal(core_transition);
                reveal(FrameTable::same_layout);
            }
        }
        self.nvme.insert(ni, nvme);
        proof {
            Self::lemma_nvme_reinsert_poll(
                &iter_core,
                &self.core,
                &old_nvme,
                &self.nvme,
                ni as int,
                &self.hosts,
                &self.devices,
                &self.peers,
                &self.arenas,
            );
        }
        res
    }

    #[cfg(feature = "nvme")]
    pub(super) fn wait_one_nvme_step(
        &mut self,
        ni: usize,
        Tracked(instance): Tracked<&TransferInstance>,
        progress: NvmeProgress,
    ) -> (r: Result<NvmeProgress, (CoreError, NvmeProgress)>)
        requires
            old(self).well_formed(),
            ni < old(self).nvme_spec()@.len(),
            instance.id() == old(self).core_spec().instance_id(),
            progress.completed < usize::MAX,
            progress.failed < usize::MAX,
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).peers_spec() == old(self).peers_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            nvme_same_config(&old(self).nvme_spec(), &final(self).nvme_spec()),
            final(self).nvme_spec()@[ni as int].pending_from(&old(self).nvme_spec()@[ni as int]),
            final(self).core_spec().node_id_spec() == old(self).core_spec().node_id_spec(),
            final(self).core_spec().instance_id() == old(self).core_spec().instance_id(),
            final(self).core_spec().tiers_spec() == old(self).core_spec().tiers_spec(),
            final(self).core_spec().timelines_spec().count_spec() == old(
                self,
            ).core_spec().timelines_spec().count_spec(),
            final(self).core_spec().timelines_spec().next_seq_spec() == old(
                self,
            ).core_spec().timelines_spec().next_seq_spec(),
            old(self).core_spec().spec_spec()@.versions_monotonic(
                final(self).core_spec().spec_spec()@,
            ),
            core_transition(
                &old(self).core_spec(),
                &final(self).core_spec(),
                old(self).nvme_spec()@[ni as int].poll_footprint(),
            ),
            r matches Ok(p) ==> p.completed + p.failed == progress.completed + progress.failed + 1,
            r matches Err((_, p)) ==> p == progress,
    {
        hide(CacheCore::well_formed);
        let ghost iter_core = self.core;
        let ghost old_nvme = self.nvme;
        let mut nvme = self.nvme.remove(ni);
        let ghost before_nvme = nvme;
        let res = nvme.wait_one_completion(&mut self.core, Tracked(instance), progress);
        proof {
            Self::lemma_nvme_poll_siblings(
                &old_nvme,
                &self.nvme,
                &before_nvme,
                &nvme,
                ni as int,
                &iter_core,
                &self.core,
                &self.hosts,
                &self.host_ctx,
                &self.devices,
                &self.peers,
                self.pending_device_bindings@,
            );
            if self.core.has_version_registry() {
                assert(self.core.all_versions_bound()) by {
                    reveal(core_transition);
                    assert forall|v: VersionId| #[trigger]
                        self.core.frames_spec().versions_spec()@.contains_key(
                            v,
                        ) implies self.core.has_version_binding(v) by {
                        assert(iter_core.frames_spec().versions_spec()@.contains_key(v));
                    }
                }
            }
            assert(self.core.frames_spec().tier_frame_sizes_spec()
                == iter_core.frames_spec().tier_frame_sizes_spec()) by {
                reveal(core_transition);
                reveal(FrameTable::same_layout);
            }
        }
        self.nvme.insert(ni, nvme);
        proof {
            Self::lemma_nvme_reinsert_poll(
                &iter_core,
                &self.core,
                &old_nvme,
                &self.nvme,
                ni as int,
                &self.hosts,
                &self.devices,
                &self.peers,
                &self.arenas,
            );
        }
        res
    }

    pub fn poll_gpu_completions(&mut self, Tracked(instance): Tracked<&TransferInstance>) -> (r:
        Result<DevicePollReport, (CoreError, DevicePollReport)>)
        requires
            old(self).well_formed(),
            instance.id() == old(self).core_spec().instance_id(),
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).peers_spec() == old(self).peers_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            final(self).core_spec().node_id_spec() == old(self).core_spec().node_id_spec(),
            final(self).core_spec().instance_id() == old(self).core_spec().instance_id(),
            final(self).core_spec().tiers_spec() == old(self).core_spec().tiers_spec(),
            old(self).core_spec().spec_spec()@.versions_monotonic(
                final(self).core_spec().spec_spec()@,
            ),
    {
        hide(CacheCore::well_formed);
        let mut total = DevicePollReport::empty();
        let mut first_err: Option<CoreError> = None;
        let mut di: usize = 0;
        while di < self.devices.len()
            invariant
                di <= self.devices@.len(),
                self.well_formed(),
                instance.id() == self.core.instance_id(),
                self.hosts == old(self).hosts,
                self.nvme == old(self).nvme,
                self.peers == old(self).peers,
                self.arenas == old(self).arenas,
                self.core.node_id_spec() == old(self).core_spec().node_id_spec(),
                self.core.instance_id() == old(self).core_spec().instance_id(),
                self.core.tiers_spec() == old(self).core_spec().tiers_spec(),
                old(self).core_spec().spec_spec()@.versions_monotonic(self.core.spec_spec()@),
            decreases self.devices@.len() - di,
        {
            let ghost iter_spec = self.core.spec_spec()@;
            let res = self.poll_one_device(di, Tracked(instance));
            proof {
                lemma_versions_monotonic_trans(
                    old(self).core.spec_spec()@,
                    iter_spec,
                    self.core.spec_spec()@,
                );
            }
            match res {
                Ok(cr) => {
                    total.events_completed = total.events_completed.saturating_add(
                        cr.events_completed,
                    );
                    total.writes_published = total.writes_published.saturating_add(
                        cr.writes_published,
                    );
                    total.writes_aborted = total.writes_aborted.saturating_add(cr.writes_aborted);
                },
                Err((e, cr)) => {
                    total.events_completed = total.events_completed.saturating_add(
                        cr.events_completed,
                    );
                    total.writes_published = total.writes_published.saturating_add(
                        cr.writes_published,
                    );
                    total.writes_aborted = total.writes_aborted.saturating_add(cr.writes_aborted);
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                },
            }
            di += 1;
        }
        match first_err {
            Some(e) => Err((e, total)),
            None => Ok(total),
        }
    }

    /// Poll all per-arena NVMe `IoUring` instances non-blockingly.
    #[cfg(feature = "nvme")]
    pub fn poll_nvme(&mut self, Tracked(instance): Tracked<&TransferInstance>) -> (r: Result<
        NvmeProgress,
        (CoreError, NvmeProgress),
    >)
        requires
            old(self).well_formed(),
            instance.id() == old(self).core_spec().instance_id(),
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).peers_spec() == old(self).peers_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            final(self).core_spec().node_id_spec() == old(self).core_spec().node_id_spec(),
            final(self).core_spec().instance_id() == old(self).core_spec().instance_id(),
            final(self).core_spec().tiers_spec() == old(self).core_spec().tiers_spec(),
            old(self).core_spec().spec_spec()@.versions_monotonic(
                final(self).core_spec().spec_spec()@,
            ),
    {
        hide(CacheCore::well_formed);
        let mut total = NvmeProgress::empty();
        let mut first_err: Option<CoreError> = None;
        let mut ni: usize = 0;
        while ni < self.nvme.len()
            invariant
                ni <= self.nvme@.len(),
                self.well_formed(),
                instance.id() == self.core.instance_id(),
                self.hosts == old(self).hosts,
                self.devices == old(self).devices,
                self.peers == old(self).peers,
                self.arenas == old(self).arenas,
                self.core.node_id_spec() == old(self).core_spec().node_id_spec(),
                self.core.instance_id() == old(self).core_spec().instance_id(),
                self.core.tiers_spec() == old(self).core_spec().tiers_spec(),
                old(self).core_spec().spec_spec()@.versions_monotonic(self.core.spec_spec()@),
            decreases self.nvme@.len() - ni,
        {
            let ghost iter_spec = self.core.spec_spec()@;
            let res = self.poll_one_nvme_up_to(ni, Tracked(instance), BITMAP_CAPACITY as usize);
            proof {
                lemma_versions_monotonic_trans(
                    old(self).core.spec_spec()@,
                    iter_spec,
                    self.core.spec_spec()@,
                );
            }
            match res {
                Ok(np) => {
                    total.completed = total.completed.saturating_add(np.completed);
                    total.failed = total.failed.saturating_add(np.failed);
                },
                Err((e, np)) => {
                    total.completed = total.completed.saturating_add(np.completed);
                    total.failed = total.failed.saturating_add(np.failed);
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                },
            }
            ni += 1;
        }
        match first_err {
            Some(e) => Err((e, total)),
            None => Ok(total),
        }
    }

    pub fn poll(&mut self, Tracked(instance): Tracked<&TransferInstance>) -> (r: Result<
        ProgressReport,
        (CoreError, ProgressReport),
    >)
        requires
            old(self).well_formed(),
            instance.id() == old(self).core_spec().instance_id(),
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            final(self).core_spec().node_id_spec() == old(self).core_spec().node_id_spec(),
            final(self).core_spec().instance_id() == old(self).core_spec().instance_id(),
            final(self).core_spec().tiers_spec() == old(self).core_spec().tiers_spec(),
            old(self).core_spec().spec_spec()@.versions_monotonic(
                final(self).core_spec().spec_spec()@,
            ),
    {
        self.poll_progress(Tracked(instance))
    }

    /// Non-blocking progress sweep across device completions, per-arena NVMe
    /// completions, and draining-frame reclamation.
    pub fn poll_progress(&mut self, Tracked(instance): Tracked<&TransferInstance>) -> (r: Result<
        ProgressReport,
        (CoreError, ProgressReport),
    >)
        requires
            old(self).well_formed(),
            instance.id() == old(self).core_spec().instance_id(),
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            final(self).core_spec().node_id_spec() == old(self).core_spec().node_id_spec(),
            final(self).core_spec().instance_id() == old(self).core_spec().instance_id(),
            final(self).core_spec().tiers_spec() == old(self).core_spec().tiers_spec(),
            old(self).core_spec().spec_spec()@.versions_monotonic(
                final(self).core_spec().spec_spec()@,
            ),
    {
        hide(CacheCore::well_formed);
        let mut report = ProgressReport::empty();
        let mut first_err: Option<CoreError> = None;
        match self.poll_gpu_completions(Tracked(instance)) {
            Ok(cr) => {
                report.cuda_events = cr.events_completed;
                report.published_gpu_puts = cr.writes_published;
            },
            Err((e, cr)) => {
                report.cuda_events = cr.events_completed;
                report.published_gpu_puts = cr.writes_published;
                first_err = Some(e);
            },
        }
        let ghost after_gpu = self.core.spec_spec()@;
        #[cfg(feature = "nvme")]
        match self.poll_nvme(Tracked(instance)) {
            Ok(np) => {
                report.nvme_completed = np.completed;
                report.nvme_failed = np.failed;
            },
            Err((e, np)) => {
                report.nvme_completed = np.completed;
                report.nvme_failed = np.failed;
                if first_err.is_none() {
                    first_err = Some(e);
                }
            },
        }
        proof {
            lemma_versions_monotonic_trans(
                old(self).core.spec_spec()@,
                after_gpu,
                self.core.spec_spec()@,
            );
        }
        report.reclaimed_frames = self.reclaim_all_draining();
        match first_err {
            Some(e) => Err((e, report)),
            None => Ok(report),
        }
    }

    /// Cleanly tear down RDMA peer sessions, synchronously drain all GPU streams
    /// and in-flight NVMe `io_uring` operations, and release storage backends in
    /// dependency order so hardware DMA never accesses freed external/owned slabs.
    pub fn shutdown(mut self, Tracked(instance): Tracked<&TransferInstance>) -> (r: BackendResult<
        (),
    >)
        requires
            self.well_formed(),
            instance.id() == self.core_spec().instance_id(),
    {
        hide(CacheCore::well_formed);
        let mut first_err: Option<CoreError> = None;
        #[cfg(feature = "rdma")]
        if let Err(e) = self.shutdown_all_peers(Tracked(instance)) {
            first_err = Some(e);
        }
        // Synchronously drain all device streams and publish/abort remaining parked puts
        // before dropping device/host memory slabs.

        let mut di: usize = 0;
        while di < self.devices.len()
            invariant
                di <= self.devices@.len(),
                self.well_formed(),
                instance.id() == self.core.instance_id(),
            decreases self.devices@.len() - di,
        {
            if let Err(e) = self.sync_one_device(di, Tracked(instance)) {
                if first_err.is_none() {
                    first_err = Some(e);
                }
            }
            di += 1;
        }
        // Drain every NVMe backend's in-flight `io_uring` operations before unregistering slabs.
        #[cfg(feature = "nvme")]
        {
            let ghost nvme_len = self.nvme@.len();
            let mut ni: usize = 0;
            while ni < self.nvme.len()
                invariant
                    ni <= self.nvme@.len(),
                    self.nvme@.len() == nvme_len,
                    self.well_formed(),
                    instance.id() == self.core.instance_id(),
                decreases nvme_len - ni,
            {
                let mut progress = NvmeProgress::empty();
                let mut steps: usize = 0;
                while steps < BITMAP_CAPACITY as usize && (self.nvme[ni].in_flight_len() > 0
                    || self.nvme[ni].staged_len() > 0)
                    invariant
                        steps <= BITMAP_CAPACITY as usize,
                        progress.completed + progress.failed == steps,
                        ni < self.nvme@.len(),
                        self.nvme@.len() == nvme_len,
                        self.well_formed(),
                        instance.id() == self.core.instance_id(),
                    decreases (BITMAP_CAPACITY as usize) - steps,
                {
                    if self.nvme[ni].staged_len() > 0 {
                        match self.submit_nvme_at(ni) {
                            Ok(n) => {
                                if n == 0 && self.nvme[ni].in_flight_len() == 0 {
                                    break;
                                }
                            },
                            Err(e) => {
                                if first_err.is_none() {
                                    first_err = Some(e);
                                }
                                break;
                            },
                        }
                    }
                    if self.nvme[ni].in_flight_len() == 0 {
                        break;
                    }
                    match self.wait_one_nvme_step(ni, Tracked(instance), progress) {
                        Ok(p) => {
                            progress = p;
                            steps += 1;
                        },
                        Err((e, _)) => {
                            if first_err.is_none() {
                                first_err = Some(e);
                            }
                            break;
                        },
                    }
                }
                ni += 1;
            }
        }
        let _ = self.reclaim_all_draining();
        self.devices.clear();
        #[cfg(feature = "nvme")]
        self.nvme.clear();
        self.hosts.clear();
        self.arenas.clear();
        match first_err {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }
}

} // verus!
