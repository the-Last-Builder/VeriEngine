//! Top-level verified `DriverGate` connecting `vericache-kernel::SlotMonitor`
//! to the pure-Rust host, CUDA, NVMe (`io_uring`), and RDMA FFI backends.
use crate::cuda_gate::CudaGate;
use crate::nvme_gate::NvmeGate;
use crate::rdma_gate::RdmaGate;
use crate::sys::bootstrap_ffi::{
    try_bootstrap_node, try_bootstrap_process, NodeBootstrap, SlotStateMirror, SlotStateView,
};
use crate::sys::cuda_ffi::{CudaDeviceSlab, ExternalDeviceSlab, ExternalStream};
use crate::sys::host_ffi::{ExternalHostSlab, HostAddr, HostSlab};
use crate::sys::nvme_ffi::{create_temp_direct, open_path_direct, DirectFile};
use crate::sys::rdma_ffi::{QpEndpointFrame, TcpChannel};
use crate::sys::DriverError;
use crate::types::{map_monitor_err, DriverPollReport, ResidentSlot, StreamId};
use vericache_kernel::monitor::SlotMonitor;
use vericache_kernel::provenance::{RegionMap, SlotToken};
use vericache_kernel::slot::{MutTicket, PinTicket};
#[cfg(verus_only)]
use vericache_kernel::timeline::timelines_monotone;
use vericache_kernel::timeline::FenceId;
use vericache_kernel::types::{
    ArenaId, ScopedKey, SlabId, SlotId, SlotState, TenantId, Ticket, TierId, TierKind, TierStats,
    STATE_DRAINING, STATE_EMPTY, STATE_MUTABLE, STATE_PUBLISHED, STATE_SEALING,
};
use vericache_tokens::storage_domain::NodeId;
#[cfg(verus_only)]
use vericache_tokens::storage_domain::{MemorySpace, SlotLoc, SPACE_GPU, SPACE_HOST, SPACE_NVME};
#[cfg(verus_only)]
use vericache_tokens::tracked::{untouched, Slot};
use vstd::prelude::*;
#[cfg(verus_only)]
use vstd::tokens::{IMapToken, KeyValueToken};

verus! {

const DEFAULT_CATALOG_BUCKETS: usize = 4096;

pub(crate) struct HostRoBacking {
    pub(crate) slab: HostSlab,
    pub(crate) num_rows: u64,
}

/// Pure proof helper carving `count` disjoint untouched `SlotToken`s for one tier `MemorySpace`.
proof fn take_tier_slot_tokens(
    tracked regions: &mut RegionMap,
    node: NodeId,
    space: MemorySpace,
    next_alloc: nat,
    count: nat,
) -> (tracked out: Map<nat, SlotToken>)
    requires
        space.alloc == next_alloc,
        forall|l: SlotLoc|
            l.node == node && l.space.alloc >= next_alloc ==> #[trigger] old(
                regions,
            ).dom().contains(l) && old(regions).map()[l] == Slot::Owned(untouched()),
    ensures
        final(regions).instance_id() == old(regions).instance_id(),
        forall|l: SlotLoc|
            l.node == node && (l.space.alloc > next_alloc || (l.space == space && l.slot_index
                >= count)) ==> #[trigger] final(regions).dom().contains(l)
                && final(regions).map()[l] == Slot::Owned(untouched()),
        forall|k: nat| k < count <==> #[trigger] out.contains_key(k),
        forall|k: nat|
            k < count ==> {
                let loc = SlotLoc { node, space, slot_index: k };
                let tok = #[trigger] out[k];
                &&& tok.well_formed()
                &&& tok.instance_id() == old(regions).instance_id()
                &&& tok.loc() == loc
                &&& tok.value() == Slot::Owned(untouched())
            },
    decreases count,
{
    broadcast use
        vstd::map::group_map_lemmas,
        vstd::imap::group_imap_lemmas,
        vstd::iset::group_iset_lemmas,
    ;

    if count == 0 {
        Map::tracked_empty()
    } else {
        let prev_n = (count - 1) as nat;
        let tracked mut m = take_tier_slot_tokens(regions, node, space, next_alloc, prev_n);
        let loc = SlotLoc { node, space, slot_index: prev_n };
        assert(regions.dom().contains(loc));
        let tracked kv = regions.remove(loc);
        let tracked tok = SlotToken::from_raw(kv);
        m.tracked_insert(prev_n, tok);
        m
    }
}

/// Pure proof helper carving one untouched `SlotToken` for a `ReadOnlySlab`.
proof fn take_single_slot_token(
    tracked regions: &mut RegionMap,
    node: NodeId,
    space: MemorySpace,
    next_alloc: nat,
) -> (tracked tok: SlotToken)
    requires
        space.alloc == next_alloc,
        forall|l: SlotLoc|
            l.node == node && l.space.alloc >= next_alloc ==> #[trigger] old(
                regions,
            ).dom().contains(l) && old(regions).map()[l] == Slot::Owned(untouched()),
    ensures
        final(regions).instance_id() == old(regions).instance_id(),
        forall|l: SlotLoc|
            l.node == node && l.space.alloc >= next_alloc + 1
                ==> #[trigger] final(regions).dom().contains(l) && final(regions).map()[l]
                == Slot::Owned(untouched()),
        tok.well_formed(),
        tok.instance_id() == old(regions).instance_id(),
        tok.loc() == (SlotLoc { node, space, slot_index: 0 }),
        tok.value() == Slot::Owned(untouched()),
{
    broadcast use vstd::imap::group_imap_lemmas, vstd::iset::group_iset_lemmas;

    let loc = SlotLoc { node, space, slot_index: 0 };
    assert(regions.dom().contains(loc));
    let tracked kv = regions.remove(loc);
    SlotToken::from_raw(kv)
}

/// Verified Layer 1 driver gate owning `SlotMonitor`, physical backing slabs/files,
/// lock-free slot-state mirror, and CUDA / NVMe / RDMA backend coordinators.
pub struct DriverGate {
    pub(crate) monitor: SlotMonitor,
    pub(crate) local_regions: Tracked<RegionMap>,
    pub(crate) next_alloc_id: Ghost<nat>,
    pub(crate) mirror: SlotStateMirror,
    pub(crate) host_slabs: Vec<Option<HostSlab>>,
    pub(crate) ro_slab_host: Vec<Option<HostRoBacking>>,
    pub(crate) tier_first_slot: Vec<u32>,
    pub(crate) tier_num_slots: Vec<u32>,
    pub(crate) cuda: CudaGate,
    pub(crate) nvme: NvmeGate,
    pub(crate) rdma: RdmaGate,
}

impl DriverGate {
    pub closed spec fn monitor_spec(&self) -> SlotMonitor {
        self.monitor
    }

    pub open spec fn valid_pin(&self, pin: &PinTicket) -> bool {
        self.monitor_spec().valid_pin(pin)
    }

    pub open spec fn pin_shares_monotone(&self, before: &Self) -> bool {
        self.monitor_spec().pin_shares_monotone(&before.monitor_spec())
    }

    pub(crate) closed spec fn regions_fresh_ok(&self) -> bool {
        &&& self.local_regions@.instance_id() == self.monitor.instance_id_spec()
        &&& forall|l: SlotLoc|
            l.node == self.monitor.node_id_spec() && l.space.alloc >= self.next_alloc_id@
                ==> #[trigger] self.local_regions@.dom().contains(l) && self.local_regions@.map()[l]
                == Slot::Owned(untouched())
        &&& forall|s: SlotId|
            self.monitor.slots_spec().valid_slot_id(s) ==> (
            #[trigger] self.monitor.slots_spec().slot_loc_spec(s)).space.alloc < self.next_alloc_id@
        &&& forall|sl: SlabId|
            self.monitor.ro_slabs_spec().valid_slab_id(sl) ==> (
            #[trigger] self.monitor.ro_slabs_spec().slab_loc_spec(sl)).space.alloc
                < self.next_alloc_id@
    }

    pub(crate) open spec fn well_formed_crate(&self) -> bool {
        &&& self.monitor.well_formed()
        &&& self.regions_fresh_ok()
        &&& self.host_slabs@.len() == self.monitor.tier_count_spec()
        &&& self.tier_first_slot@.len() == self.monitor.tier_count_spec()
        &&& self.tier_num_slots@.len() == self.monitor.tier_count_spec()
        &&& self.ro_slab_host@.len() == self.monitor.slab_count_spec()
        &&& self.cuda.well_formed(&self.monitor)
        &&& self.nvme.well_formed(&self.monitor)
        &&& self.rdma.well_formed(&self.monitor)
    }

    pub closed spec fn well_formed(&self) -> bool {
        self.well_formed_crate()
    }

    pub(crate) proof fn lemma_wf_open(&self)
        ensures
            self.well_formed() == self.well_formed_crate(),
            self.monitor_spec() == self.monitor,
    {
    }

    pub(crate) proof fn lemma_preserve_backends_monotone(&self, before: &Self)
        requires
            before.well_formed(),
            self.monitor.well_formed(),
            self.monitor.identity_preserved(&before.monitor),
            self.monitor.tier_count_spec() == before.monitor.tier_count_spec(),
            self.monitor.slab_count_spec() == before.monitor.slab_count_spec(),
            self.monitor.slots_locs_unchanged(&before.monitor),
            self.monitor.ro_slabs_unchanged(&before.monitor),
            self.monitor.mws_spec() == before.monitor.mws_spec(),
            timelines_monotone(&before.monitor.timelines_spec(), &self.monitor.timelines_spec()),
            self.local_regions == before.local_regions,
            self.next_alloc_id == before.next_alloc_id,
            self.host_slabs@.len() == before.host_slabs@.len(),
            self.tier_first_slot@.len() == before.tier_first_slot@.len(),
            self.tier_num_slots@.len() == before.tier_num_slots@.len(),
            self.ro_slab_host@.len() == before.ro_slab_host@.len(),
            self.cuda == before.cuda,
            self.nvme == before.nvme,
            self.rdma == before.rdma,
        ensures
            self.well_formed(),
            self.well_formed_crate(),
            self.monitor_spec() == self.monitor,
            before.monitor_spec() == before.monitor,
    {
        self.cuda.lemma_preserve_monotone(&before.monitor, &self.monitor);
        self.nvme.lemma_preserve_monotone(&before.monitor, &self.monitor);
        self.rdma.lemma_preserve_monotone(&before.monitor, &self.monitor);
        assert forall|s: SlotId| self.monitor.slots_spec().valid_slot_id(s) implies (
        #[trigger] self.monitor.slots_spec().slot_loc_spec(s)).space.alloc
            < self.next_alloc_id@ by {
            assert(before.monitor.slots_spec().valid_slot_id(s));
            assert(self.monitor.slots_spec().slot_loc_spec(s)
                == before.monitor.slots_spec().slot_loc_spec(s));
        }
    }

    pub(crate) proof fn lemma_preserve_regions_locs_unchanged(&self, before: &Self)
        requires
            before.well_formed(),
            self.monitor.well_formed(),
            self.monitor.identity_preserved(&before.monitor),
            self.monitor.slots_locs_unchanged(&before.monitor),
            self.monitor.ro_slabs_unchanged(&before.monitor),
            self.local_regions == before.local_regions,
            self.next_alloc_id == before.next_alloc_id,
        ensures
            self.regions_fresh_ok(),
            self.monitor_spec() == self.monitor,
            before.monitor_spec() == before.monitor,
    {
        assert forall|s: SlotId| self.monitor.slots_spec().valid_slot_id(s) implies (
        #[trigger] self.monitor.slots_spec().slot_loc_spec(s)).space.alloc
            < self.next_alloc_id@ by {
            assert(before.monitor.slots_spec().valid_slot_id(s));
            assert(self.monitor.slots_spec().slot_loc_spec(s)
                == before.monitor.slots_spec().slot_loc_spec(s));
        }
    }

    fn from_bootstrap(boot: NodeBootstrap, version_quota: u64) -> (r: Result<Self, DriverError>)
        requires
            boot.initial_partition(),
        ensures
            r matches Ok(g) ==> g.well_formed(),
    {
        if version_quota == 0 || version_quota >= u64::MAX - 1 {
            return Err(DriverError::InvalidArgument);
        }
        let NodeBootstrap {
            node,
            history_instance,
            unused_events,
            unused_shares,
            local_regions,
            version_instance,
            unused_versions,
        } = boot;
        let monitor = SlotMonitor::new(
            node,
            DEFAULT_CATALOG_BUCKETS,
            version_quota,
            history_instance,
            unused_events,
            unused_shares,
            version_instance,
            unused_versions,
        );
        let gate = Self {
            monitor,
            local_regions,
            next_alloc_id: Ghost(0),
            mirror: SlotStateMirror::new(0),
            host_slabs: Vec::new(),
            ro_slab_host: Vec::new(),
            tier_first_slot: Vec::new(),
            tier_num_slots: Vec::new(),
            cuda: CudaGate::new(),
            nvme: NvmeGate::new(),
            rdma: RdmaGate::new(),
        };
        Ok(gate)
    }

    /// Open a verified `DriverGate` claiming a process-unique `node_id`.
    pub fn open(node_id: NodeId, version_quota: u64) -> (r: Result<Self, DriverError>)
        ensures
            r matches Ok(g) ==> g.well_formed(),
    {
        let boot = match try_bootstrap_node(node_id) {
            Ok(b) => b,
            Err(e) => return Err(e),
        };
        Self::from_bootstrap(boot, version_quota)
    }

    /// Open a strict single-node process-wide `DriverGate`.
    pub fn open_process(node_id: NodeId, version_quota: u64) -> (r: Result<Self, DriverError>)
        ensures
            r matches Ok(g) ==> g.well_formed(),
    {
        let boot = match try_bootstrap_process(node_id) {
            Ok(b) => b,
            Err(e) => return Err(e),
        };
        Self::from_bootstrap(boot, version_quota)
    }

    /// Register a logical slot-size arena.
    pub fn register_arena(&mut self, slot_bytes: u64) -> (r: Result<ArenaId, DriverError>)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).pin_shares_monotone(old(self)),
    {
        let res = self.monitor.register_arena(slot_bytes);
        proof {
            self.lemma_preserve_backends_monotone(old(self));
        }
        match res {
            Ok(aid) => Ok(aid),
            Err(e) => Err(map_monitor_err(e)),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn register_tier_internal(
        &mut self,
        arena: ArenaId,
        kind: TierKind,
        device_id: u32,
        num_slots: u32,
        space_kind: u16,
        host_opt: Option<HostSlab>,
        cuda_opt: Option<CudaDeviceSlab>,
        nvme_opt: Option<DirectFile>,
    ) -> (r: Result<(TierId, SlotId), DriverError>)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).pin_shares_monotone(old(self)),
    {
        let ghost alloc = self.next_alloc_id@;
        let ghost space = MemorySpace { kind: space_kind, device: device_id, alloc };
        let ghost m_before = self.monitor;
        let tracked mut reg_backup: Map<nat, SlotToken>;
        proof {
            reg_backup =
            take_tier_slot_tokens(
                self.local_regions.borrow_mut(),
                self.monitor.node_id_spec(),
                space,
                alloc,
                num_slots as nat,
            );
            assert forall|k: nat|
                k < num_slots as nat implies !#[trigger] self.monitor.slots_spec().has_loc(
                SlotLoc { node: self.monitor.node_id_spec(), space, slot_index: k },
            ) by {
                let loc = SlotLoc { node: self.monitor.node_id_spec(), space, slot_index: k };
                if self.monitor.slots_spec().has_loc(loc) {
                    let i = choose|i: u32|
                        (i as nat) < self.monitor.slots_spec().len_spec()
                            && #[trigger] self.monitor.slots_spec().slot_loc_spec(SlotId(i)) == loc;
                    assert(self.monitor.slots_spec().slot_loc_spec(SlotId(i)).space.alloc < alloc);
                }
            }
            assert forall|sl: SlabId| self.monitor.ro_slabs_spec().valid_slab_id(sl) implies {
                let sloc = #[trigger] self.monitor.ro_slabs_spec().slab_loc_spec(sl);
                sloc.node != self.monitor.node_id_spec() || sloc.space != space || sloc.slot_index
                    >= num_slots as nat
            } by {
                let sloc = self.monitor.ro_slabs_spec().slab_loc_spec(sl);
                assert(sloc.space.alloc < alloc);
            }
        }
        self.next_alloc_id = Ghost(alloc + 1);
        let (tid, first) = match self.monitor.register_tier(
            arena,
            kind,
            device_id,
            num_slots,
            Ghost(space),
            Tracked(reg_backup),
        ) {
            Ok(pair) => pair,
            Err(e) => {
                proof {
                    self.cuda.lemma_preserve_monotone(&m_before, &self.monitor);
                    self.nvme.lemma_preserve_monotone(&m_before, &self.monitor);
                    self.rdma.lemma_preserve_monotone(&m_before, &self.monitor);
                }
                return Err(map_monitor_err(e));
            },
        };
        let mut mr_opt = None;
        if let Some(h) = &host_opt {
            self.cuda.try_register_host_slab(h);
            mr_opt = self.rdma.try_reg_host_mr(h);
        } else if let Some(d) = &cuda_opt {
            mr_opt = self.rdma.try_reg_device_mr(d);
        }
        self.host_slabs.push(host_opt);
        self.tier_first_slot.push(first.0);
        self.tier_num_slots.push(num_slots);
        self.cuda.on_tier_registered(cuda_opt, Ghost(&m_before), Ghost(&self.monitor));
        self.nvme.on_tier_registered(nvme_opt, Ghost(&m_before), Ghost(&self.monitor));
        self.rdma.on_tier_registered(mr_opt, Ghost(&m_before), Ghost(&self.monitor));
        self.mirror.ensure_len(self.monitor.slot_count());
        proof {
            assert forall|s: SlotId| self.monitor.slots_spec().valid_slot_id(s) implies (
            #[trigger] self.monitor.slots_spec().slot_loc_spec(s)).space.alloc < alloc + 1 by {
                let l = self.monitor.slots_spec().slot_loc_spec(s);
                let si = s.0;
                assert((si as nat) < self.monitor.slots_spec().len_spec());
                assert(self.monitor.slots_spec().slot_loc_spec(SlotId(si)) == l);
                assert(self.monitor.slots_spec().has_loc(l));
                if m_before.slots_spec().has_loc(l) {
                    let j = choose|j: u32|
                        (j as nat) < m_before.slots_spec().len_spec()
                            && #[trigger] m_before.slots_spec().slot_loc_spec(SlotId(j)) == l;
                    assert(m_before.slots_spec().slot_loc_spec(SlotId(j)).space.alloc < alloc);
                } else {
                    assert(l.space == space);
                }
            }
        }
        Ok((tid, first))
    }

    fn checked_tier_bytes(&self, arena: ArenaId, num_slots: u32) -> (r: Result<u64, DriverError>)
        requires
            self.well_formed(),
    {
        if num_slots == 0 {
            return Err(DriverError::InvalidArgument);
        }
        let slot_bytes = match self.monitor.arena_slot_bytes(arena) {
            Ok(b) => b,
            Err(e) => return Err(map_monitor_err(e)),
        };
        match slot_bytes.checked_mul(num_slots as u64) {
            Some(total) if total > 0 => Ok(total),
            _ => Err(DriverError::InvalidArgument),
        }
    }

    /// Allocate a 4 KiB-aligned host DRAM slab and register it as a `Dram` tier in `arena`.
    pub fn register_arena_host(&mut self, arena: ArenaId, num_slots: u32) -> (r: Result<
        (TierId, SlotId),
        DriverError,
    >)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).pin_shares_monotone(old(self)),
    {
        let total = match self.checked_tier_bytes(arena, num_slots) {
            Ok(b) if b <= usize::MAX as u64 => b as usize,
            Ok(_) => return Err(DriverError::InvalidArgument),
            Err(e) => return Err(e),
        };
        let slab = match HostSlab::alloc(total) {
            Ok(s) => s,
            Err(e) => return Err(e),
        };
        self.register_tier_internal(arena, TierKind::Dram, 0, num_slots, 0, Some(slab), None, None)
    }

    /// Adopt an externally managed host DRAM slab as a `Dram` tier in `arena`.
    pub fn register_arena_host_external(
        &mut self,
        arena: ArenaId,
        num_slots: u32,
        ext: ExternalHostSlab,
    ) -> (r: Result<(TierId, SlotId), DriverError>)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).pin_shares_monotone(old(self)),
    {
        let total = match self.checked_tier_bytes(arena, num_slots) {
            Ok(b) => b,
            Err(e) => return Err(e),
        };
        if ext.is_read_only() || (ext.byte_len() as u64) < total {
            return Err(DriverError::InvalidArgument);
        }
        let slab = HostSlab::from_external(ext);
        self.register_tier_internal(arena, TierKind::Dram, 0, num_slots, 0, Some(slab), None, None)
    }

    /// Adopt an externally mapped fixed-address CUDA device slab as a `Gpu` tier in `arena`.
    pub fn register_arena_cuda_external(
        &mut self,
        arena: ArenaId,
        device_id: u32,
        num_slots: u32,
        ext: ExternalDeviceSlab,
    ) -> (r: Result<(TierId, SlotId), DriverError>)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).pin_shares_monotone(old(self)),
    {
        let total = match self.checked_tier_bytes(arena, num_slots) {
            Ok(b) => b,
            Err(e) => return Err(e),
        };
        if (ext.byte_len() as u64) < total {
            return Err(DriverError::InvalidArgument);
        }
        let slab = match CudaDeviceSlab::adopt_external(device_id, ext) {
            Ok(s) => s,
            Err(e) => return Err(e),
        };
        self.register_tier_internal(
            arena,
            TierKind::Gpu,
            device_id,
            num_slots,
            1,
            None,
            Some(slab),
            None,
        )
    }

    /// Allocate an owned CUDA device slab and register it as a `Gpu` tier in `arena`.
    pub fn register_arena_cuda(&mut self, arena: ArenaId, device_id: u32, num_slots: u32) -> (r:
        Result<(TierId, SlotId), DriverError>)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).pin_shares_monotone(old(self)),
    {
        let total = match self.checked_tier_bytes(arena, num_slots) {
            Ok(b) if b <= usize::MAX as u64 => b as usize,
            Ok(_) => return Err(DriverError::InvalidArgument),
            Err(e) => return Err(e),
        };
        let slab = match CudaDeviceSlab::alloc(device_id, total) {
            Ok(s) => s,
            Err(e) => return Err(e),
        };
        self.register_tier_internal(
            arena,
            TierKind::Gpu,
            device_id,
            num_slots,
            1,
            None,
            Some(slab),
            None,
        )
    }

    /// Create an unlinked temporary `O_DIRECT` file in `dir` and register it as an `Nvme` tier.
    pub fn register_arena_nvme_temp(&mut self, arena: ArenaId, dir: &str, num_slots: u32) -> (r:
        Result<(TierId, SlotId), DriverError>)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).pin_shares_monotone(old(self)),
    {
        let total = match self.checked_tier_bytes(arena, num_slots) {
            Ok(b) => b,
            Err(e) => return Err(e),
        };
        let file = match create_temp_direct(dir, total) {
            Ok(f) => f,
            Err(e) => return Err(e),
        };
        self.register_tier_internal(arena, TierKind::Nvme, 0, num_slots, 2, None, None, Some(file))
    }

    /// Open a persistent `O_DIRECT` file or block device and register it as an `Nvme` tier.
    pub fn register_arena_nvme_path(
        &mut self,
        arena: ArenaId,
        path: &str,
        base_offset: u64,
        num_slots: u32,
        read_only: bool,
        create_if_missing: bool,
    ) -> (r: Result<(TierId, SlotId), DriverError>)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).pin_shares_monotone(old(self)),
    {
        let total = match self.checked_tier_bytes(arena, num_slots) {
            Ok(b) => b,
            Err(e) => return Err(e),
        };
        let file = match open_path_direct(path, base_offset, total, read_only, create_if_missing) {
            Ok(f) => f,
            Err(e) => return Err(e),
        };
        self.register_tier_internal(arena, TierKind::Nvme, 0, num_slots, 2, None, None, Some(file))
    }

    /// Adopt an externally owned CUDA stream handle (`CUstream`) and bind a FIFO timeline.
    pub fn register_external_stream(&mut self, device_id: u32, ext: ExternalStream) -> (r: Result<
        StreamId,
        DriverError,
    >)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).pin_shares_monotone(old(self)),
    {
        let ghost m_before = self.monitor;
        let res = self.cuda.register_external_stream(&mut self.monitor, device_id, ext);
        proof {
            self.nvme.lemma_preserve_monotone(&m_before, &self.monitor);
            self.rdma.lemma_preserve_monotone(&m_before, &self.monitor);
            self.lemma_preserve_regions_locs_unchanged(old(self));
        }
        res
    }

    /// Create an owned non-blocking CUDA stream on `device_id`.
    pub fn create_stream(&mut self, device_id: u32) -> (r: Result<StreamId, DriverError>)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).pin_shares_monotone(old(self)),
    {
        let ghost m_before = self.monitor;
        let res = self.cuda.create_stream(&mut self.monitor, device_id);
        proof {
            self.nvme.lemma_preserve_monotone(&m_before, &self.monitor);
            self.rdma.lemma_preserve_monotone(&m_before, &self.monitor);
            self.lemma_preserve_regions_locs_unchanged(old(self));
        }
        res
    }

    fn register_ro_slab_internal(
        &mut self,
        num_rows: u64,
        row_bytes: u64,
        backing_kind: TierKind,
        space_kind: u16,
        host_opt: Option<HostRoBacking>,
        nvme_opt: Option<DirectFile>,
    ) -> (r: Result<SlabId, DriverError>)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).pin_shares_monotone(old(self)),
    {
        if num_rows == 0 || row_bytes == 0 || num_rows > u64::MAX / row_bytes {
            return Err(DriverError::InvalidArgument);
        }
        let ghost alloc = self.next_alloc_id@;
        let ghost space = MemorySpace { kind: space_kind, device: 0, alloc };
        let ghost m_before = self.monitor;
        let tracked tok: SlotToken;
        proof {
            tok =
            take_single_slot_token(
                self.local_regions.borrow_mut(),
                self.monitor.node_id_spec(),
                space,
                alloc,
            );
            let loc = tok.loc();
            if self.monitor.slots_spec().has_loc(loc) {
                let i = choose|i: u32|
                    (i as nat) < self.monitor.slots_spec().len_spec()
                        && #[trigger] self.monitor.slots_spec().slot_loc_spec(SlotId(i)) == loc;
                assert(self.monitor.slots_spec().slot_loc_spec(SlotId(i)).space.alloc < alloc);
            }
            assert forall|sl: SlabId|
                self.monitor.ro_slabs_spec().valid_slab_id(
                    sl,
                ) implies #[trigger] self.monitor.ro_slabs_spec().slab_loc_spec(sl) != loc by {
                assert(self.monitor.ro_slabs_spec().slab_loc_spec(sl).space.alloc < alloc);
            }
        }
        self.next_alloc_id = Ghost(alloc + 1);
        let ghost total_len: nat = (num_rows as nat) * (row_bytes as nat);
        let sid = match self.monitor.register_ro_slab(
            num_rows,
            row_bytes,
            backing_kind,
            Ghost(space),
            Tracked(tok),
            Ghost(Seq::new(total_len, |_i: int| 0u8)),
        ) {
            Ok(id) => id,
            Err(e) => {
                proof {
                    self.cuda.lemma_preserve_monotone(&m_before, &self.monitor);
                    self.nvme.lemma_preserve_monotone(&m_before, &self.monitor);
                    self.rdma.lemma_preserve_monotone(&m_before, &self.monitor);
                }
                return Err(map_monitor_err(e));
            },
        };
        if let Some(h) = &host_opt {
            self.cuda.try_register_host_slab(&h.slab);
        }
        self.ro_slab_host.push(host_opt);
        self.nvme.on_ro_slab_registered(nvme_opt, Ghost(&m_before), Ghost(&self.monitor));
        proof {
            self.cuda.lemma_preserve_monotone(&m_before, &self.monitor);
            self.rdma.lemma_preserve_monotone(&m_before, &self.monitor);
            assert forall|sl: SlabId| self.monitor.ro_slabs_spec().valid_slab_id(sl) implies (
            #[trigger] self.monitor.ro_slabs_spec().slab_loc_spec(sl)).space.alloc < alloc + 1 by {
                if sl == sid {
                    assert(self.monitor.ro_slabs_spec().slab_loc_spec(sl).space == space);
                } else {
                    let i = sl.0 as int;
                    assert(0 <= i < m_before.slab_count_spec());
                    assert(SlabId(i as u16) == sl);
                    assert(self.monitor.ro_slabs_spec().slab_loc_spec(sl)
                        == m_before.ro_slabs_spec().slab_loc_spec(sl));
                }
            }
            assert forall|s: SlotId| self.monitor.slots_spec().valid_slot_id(s) implies (
            #[trigger] self.monitor.slots_spec().slot_loc_spec(s)).space.alloc < alloc + 1 by {
                assert(m_before.slots_spec().slot_loc_spec(s).space.alloc < alloc);
            }
        }
        Ok(sid)
    }

    /// Register an immutable host DRAM `ReadOnlySlab` (e.g. embedding/table rows).
    pub fn register_ro_slab_host(&mut self, num_rows: u64, row_bytes: u64, slab: HostSlab) -> (r:
        Result<SlabId, DriverError>)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).pin_shares_monotone(old(self)),
    {
        let total = match num_rows.checked_mul(row_bytes) {
            Some(t) if t > 0 => t,
            _ => return Err(DriverError::InvalidArgument),
        };
        if (slab.byte_len() as u64) < total {
            return Err(DriverError::InvalidArgument);
        }
        self.register_ro_slab_internal(
            num_rows,
            row_bytes,
            TierKind::Dram,
            0,
            Some(HostRoBacking { slab, num_rows }),
            None,
        )
    }

    /// Register an immutable NVMe `O_DIRECT` `ReadOnlySlab`.
    pub fn register_ro_slab_nvme(&mut self, num_rows: u64, row_bytes: u64, file: DirectFile) -> (r:
        Result<SlabId, DriverError>)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).pin_shares_monotone(old(self)),
    {
        let total = match num_rows.checked_mul(row_bytes) {
            Some(t) if t > 0 => t,
            _ => return Err(DriverError::InvalidArgument),
        };
        if file.byte_len() < total {
            return Err(DriverError::InvalidArgument);
        }
        self.register_ro_slab_internal(num_rows, row_bytes, TierKind::Nvme, 2, None, Some(file))
    }

    /// Allocate and register an immutable owned host DRAM `ReadOnlySlab` initialized from `bytes`.
    pub fn register_ro_slab_host_bytes(
        &mut self,
        num_rows: u64,
        row_bytes: u64,
        bytes: &[u8],
    ) -> (r: Result<SlabId, DriverError>)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).pin_shares_monotone(old(self)),
    {
        let total = match num_rows.checked_mul(row_bytes) {
            Some(t) if t > 0 => t,
            _ => return Err(DriverError::InvalidArgument),
        };
        if (bytes.len() as u64) != total {
            return Err(DriverError::InvalidArgument);
        }
        let slab = match HostSlab::alloc(bytes.len()) {
            Ok(s) => s,
            Err(e) => return Err(e),
        };
        if let Err(e) = slab.write_slice(0, bytes) {
            return Err(e);
        }
        self.register_ro_slab_host(num_rows, row_bytes, slab)
    }

    /// Adopt and register an externally owned host DRAM `ReadOnlySlab`.
    pub fn register_ro_slab_host_external(
        &mut self,
        num_rows: u64,
        row_bytes: u64,
        ext: ExternalHostSlab,
    ) -> (r: Result<SlabId, DriverError>)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).pin_shares_monotone(old(self)),
    {
        let slab = HostSlab::from_external(ext);
        self.register_ro_slab_host(num_rows, row_bytes, slab)
    }

    /// Open a persistent `O_DIRECT` file and register it as an immutable NVMe `ReadOnlySlab`.
    pub fn register_ro_slab_nvme_path(
        &mut self,
        num_rows: u64,
        row_bytes: u64,
        path: &str,
        base_offset: u64,
    ) -> (r: Result<SlabId, DriverError>)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).pin_shares_monotone(old(self)),
    {
        let total = match num_rows.checked_mul(row_bytes) {
            Some(t) if t > 0 => t,
            _ => return Err(DriverError::InvalidArgument),
        };
        if row_bytes % 4096 != 0 {
            return Err(DriverError::InvalidArgument);
        }
        let file = match open_path_direct(path, base_offset, total, true, false) {
            Ok(f) => f,
            Err(e) => return Err(e),
        };
        self.register_ro_slab_nvme(num_rows, row_bytes, file)
    }

    /// Initialize RDMA device (`PD`, `CQ`, Type-2B MW support check) and register existing slabs.
    pub fn init_rdma_device(&mut self, device_name: Option<&str>, port: u8, gid_index: u32) -> (r:
        Result<QpEndpointFrame, DriverError>)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).pin_shares_monotone(old(self)),
    {
        let mut dev_slice: Vec<Option<CudaDeviceSlab>> = Vec::new();
        let n = self.host_slabs.len();
        let mut i: usize = 0;
        while i < n
            invariant
                i <= n,
                n == self.host_slabs@.len(),
                dev_slice@.len() == i,
                self.well_formed(),
            decreases n - i,
        {
            if i <= u16::MAX as usize {
                let d_opt = match self.cuda.device_slab(TierId(i as u16)) {
                    Some(d) => Some(d.clone()),
                    None => None,
                };
                dev_slice.push(d_opt);
            } else {
                dev_slice.push(None);
            }
            i += 1;
        }
        proof {
            self.rdma.lemma_well_formed_mr_count(&self.monitor);
        }
        self.rdma.init_rdma_device(
            self.monitor.node_id(),
            device_name,
            port,
            gid_index,
            self.host_slabs.as_slice(),
            dev_slice.as_slice(),
        )
    }

    /// Register a remote RDMA peer TCP control channel and optional RC QP endpoint.
    pub fn add_rdma_peer(
        &mut self,
        peer_id: NodeId,
        tcp_channel: TcpChannel,
        remote_ep: Option<QpEndpointFrame>,
    ) -> (r: Result<Option<QpEndpointFrame>, DriverError>)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).pin_shares_monotone(old(self)),
    {
        let ghost m_before = self.monitor;
        let res = self.rdma.add_rdma_peer(&mut self.monitor, peer_id, tcp_channel, remote_ep);
        proof {
            self.cuda.lemma_preserve_monotone(&m_before, &self.monitor);
            self.nvme.lemma_preserve_monotone(&m_before, &self.monitor);
            self.lemma_preserve_regions_locs_unchanged(old(self));
        }
        res
    }

    /// Complete the 2-sided RC QP handshake (`INIT -> RTR -> RTS`) for an already registered peer.
    pub fn connect_rdma_peer(&mut self, peer_id: NodeId, remote_ep: QpEndpointFrame) -> (r: Result<
        (),
        DriverError,
    >)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).pin_shares_monotone(old(self)),
    {
        let res = self.rdma.connect_rdma_peer(peer_id, remote_ep);
        proof {
            crate::types::lemma_pin_monotone_refl(&self.monitor);
        }
        res
    }

    /// Allocate a `Mutable` slot in `(arena, tier)` for `tenant`.
    pub fn alloc_mut(&mut self, arena: ArenaId, tier: TierId, tenant: TenantId) -> (r: Result<
        MutTicket,
        DriverError,
    >)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).pin_shares_monotone(old(self)),
    {
        let td = match self.monitor.tier_descriptor(tier) {
            Ok(d) => d,
            Err(e) => return Err(map_monitor_err(e)),
        };
        if td.arena.0 != arena.0 {
            return Err(DriverError::InvalidArgument);
        }
        let tk = match self.monitor.alloc_mut(tenant, tier) {
            Ok(t) => t,
            Err(e) => {
                proof {
                    self.lemma_preserve_backends_monotone(old(self));
                }
                return Err(map_monitor_err(e));
            },
        };
        self.mirror.set(tk.slot().0 as usize, STATE_MUTABLE);
        proof {
            self.lemma_preserve_backends_monotone(old(self));
        }
        Ok(tk)
    }

    /// Allocate a `Mutable` slot using same-FIFO-stream ordered handoff.
    pub fn alloc_mut_ordered_handoff(
        &mut self,
        arena: ArenaId,
        tier: TierId,
        tenant: TenantId,
        stream_id: StreamId,
    ) -> (r: Result<MutTicket, DriverError>)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).pin_shares_monotone(old(self)),
    {
        let td = match self.monitor.tier_descriptor(tier) {
            Ok(d) => d,
            Err(e) => return Err(map_monitor_err(e)),
        };
        if td.arena.0 != arena.0 {
            return Err(DriverError::InvalidArgument);
        }
        let tl = match self.cuda.stream_timeline(stream_id) {
            Ok(t) => t,
            Err(e) => return Err(e),
        };
        let tk = match self.monitor.alloc_mut_ordered_handoff(tenant, tier, tl) {
            Ok(t) => t,
            Err(e) => {
                proof {
                    self.lemma_preserve_backends_monotone(old(self));
                }
                return Err(map_monitor_err(e));
            },
        };
        self.mirror.set(tk.slot().0 as usize, STATE_MUTABLE);
        proof {
            self.lemma_preserve_backends_monotone(old(self));
        }
        Ok(tk)
    }

    pub(crate) fn host_slot_base(
        &self,
        slot: SlotId,
        expected_gen: u64,
        require_mutable: bool,
    ) -> (r: Result<(usize, usize, u64), DriverError>)
        requires
            self.well_formed(),
        ensures
            r matches Ok((t_idx, _, _)) ==> t_idx < self.host_slabs@.len()
                && self.host_slabs@[t_idx as int] is Some,
    {
        let meta = match self.monitor.slot_meta(slot) {
            Ok(m) => m,
            Err(e) => return Err(map_monitor_err(e)),
        };
        if meta.generation != expected_gen {
            return Err(DriverError::Busy);
        }
        if require_mutable {
            if meta.state != STATE_MUTABLE {
                return Err(DriverError::Busy);
            }
        } else if meta.active_local_pins == 0 {
            return Err(DriverError::Busy);
        }
        let td = match self.monitor.tier_descriptor(meta.tier) {
            Ok(d) => d,
            Err(e) => return Err(map_monitor_err(e)),
        };
        if !matches!(td.kind, TierKind::Dram) {
            return Err(DriverError::InvalidArgument);
        }
        let fidx = match self.monitor.slot_frame_index(slot) {
            Ok(f) => f,
            Err(e) => return Err(map_monitor_err(e)),
        };
        let t_idx = meta.tier.0 as usize;
        if t_idx >= self.host_slabs.len() || self.host_slabs[t_idx].is_none() {
            return Err(DriverError::InvalidArgument);
        }
        let base_u64 = match (fidx as u64).checked_mul(td.slot_bytes) {
            Some(b) if b <= usize::MAX as u64 => b,
            _ => return Err(DriverError::InvalidArgument),
        };
        Ok((t_idx, base_u64 as usize, td.slot_bytes))
    }

    /// Write bytes into a `Mutable` host DRAM slot at `[offset, offset + data.len())`.
    pub fn write_mut_host(&self, ticket: &MutTicket, offset: usize, data: &[u8]) -> (r: Result<
        (),
        DriverError,
    >)
        requires
            self.well_formed(),
    {
        let (t_idx, base, slot_bytes) = match self.host_slot_base(
            ticket.slot(),
            ticket.generation(),
            true,
        ) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let end = match (offset as u64).checked_add(data.len() as u64) {
            Some(e) if e <= slot_bytes => e,
            _ => return Err(DriverError::InvalidArgument),
        };
        let _ = end;
        let abs = match base.checked_add(offset) {
            Some(a) => a,
            None => return Err(DriverError::InvalidArgument),
        };
        match &self.host_slabs[t_idx] {
            Some(slab) => slab.write_slice(abs, data),
            None => Err(DriverError::InvalidArgument),
        }
    }

    /// Read bytes from a `Mutable` host DRAM slot at `[offset, offset + out.len())`.
    pub fn read_mut_host(&self, ticket: &MutTicket, offset: usize, out: &mut [u8]) -> (r: Result<
        (),
        DriverError,
    >)
        requires
            self.well_formed(),
    {
        let (t_idx, base, slot_bytes) = match self.host_slot_base(
            ticket.slot(),
            ticket.generation(),
            true,
        ) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let end = match (offset as u64).checked_add(out.len() as u64) {
            Some(e) if e <= slot_bytes => e,
            _ => return Err(DriverError::InvalidArgument),
        };
        let _ = end;
        let abs = match base.checked_add(offset) {
            Some(a) => a,
            None => return Err(DriverError::InvalidArgument),
        };
        match &self.host_slabs[t_idx] {
            Some(slab) => slab.read_slice(abs, out),
            None => Err(DriverError::InvalidArgument),
        }
    }

    /// Read bytes from a pinned host DRAM slot at `[offset, offset + out.len())`.
    pub fn read_pin_host(&self, ticket: &PinTicket, offset: usize, out: &mut [u8]) -> (r: Result<
        (),
        DriverError,
    >)
        requires
            self.well_formed(),
    {
        let (t_idx, base, slot_bytes) = match self.host_slot_base(
            ticket.slot(),
            ticket.generation(),
            false,
        ) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let end = match (offset as u64).checked_add(out.len() as u64) {
            Some(e) if e <= slot_bytes => e,
            _ => return Err(DriverError::InvalidArgument),
        };
        let _ = end;
        let abs = match base.checked_add(offset) {
            Some(a) => a,
            None => return Err(DriverError::InvalidArgument),
        };
        match &self.host_slabs[t_idx] {
            Some(slab) => slab.read_slice(abs, out),
            None => Err(DriverError::InvalidArgument),
        }
    }

    /// Seal a `Mutable` slot under `key`. Synchronous (`None`) publishes immediately;
    /// stream-ordered (`Some(stream)`) records a `CudaEvent` fence and publishes on `poll`.
    pub fn seal_mut(
        &mut self,
        ticket: MutTicket,
        key: ScopedKey,
        stream_opt: Option<StreamId>,
    ) -> (r: Result<(PinTicket, Option<FenceId>), DriverError>)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).pin_shares_monotone(old(self)),
            r matches Ok((pin, _)) ==> final(self).valid_pin(&pin),
    {
        let tl_opt = match stream_opt {
            None => None,
            Some(sid) => match self.cuda.stream_timeline(sid) {
                Ok(t) => Some(t),
                Err(e) => return Err(e),
            },
        };
        let slot = ticket.slot();
        let ghost bytes_len: nat = if self.monitor.slots_spec().valid_slot_id(slot) {
            self.monitor.slots_spec().slot_ref_spec(slot).slot_len as nat
        } else {
            0
        };
        let (pin, wt) = match self.monitor.seal_mut_with_write(
            ticket,
            key,
            tl_opt,
            Ghost(Seq::new(bytes_len, |_i: int| 0u8)),
        ) {
            Ok(pair) => pair,
            Err(e) => {
                proof {
                    self.lemma_preserve_backends_monotone(old(self));
                }
                return Err(map_monitor_err(e));
            },
        };
        self.mirror.set(slot.0 as usize, STATE_SEALING);
        let ghost m_after_seal = self.monitor;
        proof {
            self.lemma_preserve_backends_monotone(old(self));
        }
        match stream_opt {
            None => {
                if let Err(e) = self.monitor.publish_slot(slot) {
                    let _ = self.monitor.release_pin(pin);
                    proof {
                        self.cuda.lemma_preserve_monotone(&m_after_seal, &self.monitor);
                        self.nvme.lemma_preserve_monotone(&m_after_seal, &self.monitor);
                        self.rdma.lemma_preserve_monotone(&m_after_seal, &self.monitor);
                        self.lemma_preserve_regions_locs_unchanged(old(self));
                        crate::types::lemma_pin_monotone_after_rollback(
                            &old(self).monitor,
                            &m_after_seal,
                            &self.monitor,
                            slot,
                        );
                    }
                    return Err(map_monitor_err(e));
                }
                self.mirror.set(slot.0 as usize, STATE_PUBLISHED);
                proof {
                    self.cuda.lemma_preserve_monotone(&m_after_seal, &self.monitor);
                    self.nvme.lemma_preserve_monotone(&m_after_seal, &self.monitor);
                    self.rdma.lemma_preserve_monotone(&m_after_seal, &self.monitor);
                    self.lemma_preserve_regions_locs_unchanged(old(self));
                    self.monitor.lemma_pin_shares_monotone_preserves_pin(&m_after_seal, &pin);
                    Self::lemma_pin_monotone_trans(
                        &old(self).monitor,
                        &m_after_seal,
                        &self.monitor,
                    );
                }
                Ok((pin, None))
            },
            Some(sid) => {
                let fid = match self.cuda.record_fence_for_ticket(&mut self.monitor, sid, wt) {
                    Ok(f) => f,
                    Err(e) => {
                        let ghost m_before_rel = self.monitor;
                        let _ = self.monitor.release_pin(pin);
                        proof {
                            self.cuda.lemma_preserve_monotone(&m_before_rel, &self.monitor);
                            self.nvme.lemma_preserve_monotone(&m_after_seal, &self.monitor);
                            self.rdma.lemma_preserve_monotone(&m_after_seal, &self.monitor);
                            self.lemma_preserve_regions_locs_unchanged(old(self));
                            crate::types::lemma_pin_monotone_after_rollback(
                                &old(self).monitor,
                                &m_before_rel,
                                &self.monitor,
                                slot,
                            );
                        }
                        return Err(e);
                    },
                };
                let ghost m_after_fence = self.monitor;
                let _ = self.monitor.retain_fence(fid);
                proof {
                    self.cuda.lemma_preserve_monotone(&m_after_fence, &self.monitor);
                }
                self.cuda.track_pending_seal(slot, wt, fid);
                proof {
                    self.nvme.lemma_preserve_monotone(&m_after_seal, &self.monitor);
                    self.rdma.lemma_preserve_monotone(&m_after_seal, &self.monitor);
                    self.lemma_preserve_regions_locs_unchanged(old(self));
                    self.monitor.lemma_pin_shares_monotone_preserves_pin(&m_after_seal, &pin);
                    Self::lemma_pin_monotone_trans(
                        &old(self).monitor,
                        &m_after_seal,
                        &self.monitor,
                    );
                }
                Ok((pin, Some(fid)))
            },
        }
    }

    pub(crate) proof fn lemma_pin_monotone_trans(
        m0: &SlotMonitor,
        m1: &SlotMonitor,
        m2: &SlotMonitor,
    )
        requires
            m1.pin_shares_monotone(m0),
            m2.pin_shares_monotone(m1),
        ensures
            m2.pin_shares_monotone(m0),
    {
        broadcast use vstd::set::group_set_lemmas;

        assert forall|s: SlotId|
            m0.slots_spec().valid_slot_id(s) implies #[trigger] m2.slots_spec().slot_loc_spec(s)
            == m0.slots_spec().slot_loc_spec(s) && (m0.slots_spec().ghost_spec(
            s,
        ).active_pin_shares.len() > 0 ==> (m2.slots_spec().meta_spec(s).generation
            == m0.slots_spec().meta_spec(s).generation && m0.slots_spec().ghost_spec(
            s,
        ).active_pin_shares.subset_of(m2.slots_spec().ghost_spec(s).active_pin_shares))) by {
            assert(m1.slots_spec().slot_loc_spec(s) == m0.slots_spec().slot_loc_spec(s));
            assert(m2.slots_spec().slot_loc_spec(s) == m1.slots_spec().slot_loc_spec(s));
            if m0.slots_spec().ghost_spec(s).active_pin_shares.len() > 0 {
                let sh = m0.slots_spec().ghost_spec(s).active_pin_shares.choose();
                assert(m1.slots_spec().ghost_spec(s).active_pin_shares.contains(sh));
                assert(m1.slots_spec().ghost_spec(s).active_pin_shares.len() > 0);
            }
        }
    }

    /// Release an unsealed `Mutable` slot (`Mutable -> Draining`), optionally ordered on a stream.
    pub fn free_mut(&mut self, ticket: MutTicket, stream_opt: Option<StreamId>) -> (r: Result<
        (),
        DriverError,
    >)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).pin_shares_monotone(old(self)),
    {
        let tl_opt = match stream_opt {
            None => None,
            Some(sid) => match self.cuda.stream_timeline(sid) {
                Ok(t) => Some(t),
                Err(e) => return Err(e),
            },
        };
        let slot = ticket.slot();
        if let Err(e) = self.monitor.free_mut(ticket, tl_opt) {
            proof {
                self.lemma_preserve_backends_monotone(old(self));
            }
            return Err(map_monitor_err(e));
        }
        self.mirror.set(slot.0 as usize, STATE_DRAINING);
        proof {
            self.lemma_preserve_backends_monotone(old(self));
        }
        Ok(())
    }

    /// Pin a `Published` slot by `(key, tier)` and obtain a move-only `PinTicket`.
    pub fn pin(&mut self, key: ScopedKey, tier: TierId) -> (r: Result<PinTicket, DriverError>)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).pin_shares_monotone(old(self)),
            r matches Ok(pin) ==> final(self).valid_pin(&pin),
    {
        let res = self.monitor.pin(key, tier);
        proof {
            self.lemma_preserve_backends_monotone(old(self));
        }
        match res {
            Ok(pin) => Ok(pin),
            Err(e) => Err(map_monitor_err(e)),
        }
    }

    /// Consume a move-only `PinTicket`, returning its read share to `SlotMonitor`.
    pub fn release_pin(&mut self, ticket: PinTicket) -> (r: Result<(), DriverError>)
        requires
            old(self).well_formed(),
            old(self).valid_pin(&ticket),
        ensures
            final(self).well_formed(),
            r is Ok,
    {
        let res = self.monitor.release_pin(ticket);
        proof {
            self.lemma_preserve_backends_monotone(old(self));
        }
        match res {
            Ok(()) => Ok(()),
            Err(e) => Err(map_monitor_err(e)),
        }
    }

    /// Evict `(key, tier)` from the catalog (`Published -> Draining`).
    pub fn evict(&mut self, key: ScopedKey, tier: TierId, unlink_if_pinned: bool) -> (r: Result<
        SlotId,
        DriverError,
    >)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).pin_shares_monotone(old(self)),
    {
        let sid = match self.monitor.evict(key, tier, unlink_if_pinned) {
            Ok(s) => s,
            Err(e) => {
                proof {
                    self.lemma_preserve_backends_monotone(old(self));
                }
                return Err(map_monitor_err(e));
            },
        };
        self.mirror.set(sid.0 as usize, STATE_DRAINING);
        proof {
            self.lemma_preserve_backends_monotone(old(self));
        }
        Ok(sid)
    }

    /// Reclaim up to `max_blocks` unreferenced, ticket-retired `Draining` slots in `(arena, tier)`.
    pub fn reclaim(&mut self, arena: ArenaId, tier: TierId, max_blocks: usize) -> (r: Result<
        usize,
        DriverError,
    >)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).pin_shares_monotone(old(self)),
    {
        let td = match self.monitor.tier_descriptor(tier) {
            Ok(d) => d,
            Err(e) => return Err(map_monitor_err(e)),
        };
        if td.arena.0 != arena.0 {
            return Err(DriverError::InvalidArgument);
        }
        let t_idx = tier.0 as usize;
        let first = self.tier_first_slot[t_idx];
        let count = self.tier_num_slots[t_idx];
        let mut reclaimed: usize = 0;
        let mut k: u32 = 0;
        while k < count && reclaimed < max_blocks
            invariant
                k <= count,
                reclaimed <= max_blocks,
                self.well_formed(),
                self.pin_shares_monotone(old(self)),
                self.monitor.identity_preserved(&old(self).monitor),
                self.monitor.slots_locs_unchanged(&old(self).monitor),
                self.monitor.ro_slabs_unchanged(&old(self).monitor),
                self.monitor.tier_count_spec() == old(self).monitor.tier_count_spec(),
                self.monitor.mws_spec() == old(self).monitor.mws_spec(),
                self.monitor.timelines_spec() == old(self).monitor.timelines_spec(),
                self.local_regions == old(self).local_regions,
                self.next_alloc_id == old(self).next_alloc_id,
                self.cuda == old(self).cuda,
                self.nvme == old(self).nvme,
                self.rdma == old(self).rdma,
            decreases count - k,
        {
            if let Some(raw_id) = first.checked_add(k) {
                let sid = SlotId(raw_id);
                if let Ok(SlotState::Draining) = self.monitor.slot_state(sid) {
                    let ghost prev = *self;
                    if self.monitor.reclaim_slot(sid).is_ok() {
                        self.mirror.set(raw_id as usize, STATE_EMPTY);
                        reclaimed += 1;
                        proof {
                            self.lemma_preserve_backends_monotone(&prev);
                            Self::lemma_pin_monotone_trans(
                                &old(self).monitor,
                                &prev.monitor,
                                &self.monitor,
                            );
                        }
                    }
                }
            }
            k += 1;
        }
        Ok(reclaimed)
    }

    pub fn record_sync(&mut self, stream_id: StreamId) -> (r: Result<Ticket, DriverError>)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).pin_shares_monotone(old(self)),
    {
        let ghost m_before = self.monitor;
        let res = self.cuda.record_sync(&mut self.monitor, stream_id);
        proof {
            self.nvme.lemma_preserve_monotone(&m_before, &self.monitor);
            self.rdma.lemma_preserve_monotone(&m_before, &self.monitor);
            self.lemma_preserve_regions_locs_unchanged(old(self));
        }
        res
    }

    pub fn record_fence(&mut self, stream_id: StreamId) -> (r: Result<FenceId, DriverError>)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).pin_shares_monotone(old(self)),
    {
        let ghost m_before = self.monitor;
        let res = self.cuda.record_fence(&mut self.monitor, stream_id);
        proof {
            self.nvme.lemma_preserve_monotone(&m_before, &self.monitor);
            self.rdma.lemma_preserve_monotone(&m_before, &self.monitor);
            self.lemma_preserve_regions_locs_unchanged(old(self));
        }
        res
    }

    pub fn retain_fence(&mut self, fence: FenceId) -> (r: Result<(), DriverError>)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).pin_shares_monotone(old(self)),
    {
        let res = self.monitor.retain_fence(fence);
        proof {
            self.lemma_preserve_backends_monotone(old(self));
        }
        match res {
            Ok(()) => Ok(()),
            Err(e) => Err(map_monitor_err(e)),
        }
    }

    pub fn release_fence(&mut self, fence: FenceId) -> (r: Result<(), DriverError>)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).pin_shares_monotone(old(self)),
    {
        let res = self.monitor.release_fence(fence);
        proof {
            self.lemma_preserve_backends_monotone(old(self));
        }
        match res {
            Ok(()) => Ok(()),
            Err(e) => Err(map_monitor_err(e)),
        }
    }

    /// Fail-closed multi-fence stream wait (ZERO `EventFence::raw_handle()` escape).
    pub fn stream_wait_fences(&self, stream_id: StreamId, fences: &[FenceId]) -> (r: Result<
        (),
        DriverError,
    >)
        requires
            self.well_formed(),
    {
        self.cuda.stream_wait_fences(&self.monitor, stream_id, fences)
    }

    /// Record a read ticket on a pinned slot.
    pub fn record_read(&mut self, ticket: &PinTicket, read_ticket: Ticket) -> (r: Result<
        (),
        DriverError,
    >)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).pin_shares_monotone(old(self)),
    {
        let res = self.monitor.record_read(ticket, read_ticket);
        proof {
            self.lemma_preserve_backends_monotone(old(self));
        }
        match res {
            Ok(()) => Ok(()),
            Err(e) => Err(map_monitor_err(e)),
        }
    }

    /// Record a read ticket across a batch of pinned slots.
    pub fn record_reads(&mut self, tickets: &[&PinTicket], read_ticket: Ticket) -> (r: Result<
        (),
        DriverError,
    >)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).pin_shares_monotone(old(self)),
    {
        let len = tickets.len();
        let mut i: usize = 0;
        while i < len
            invariant
                i <= len,
                len == tickets@.len(),
                self.well_formed(),
                self.pin_shares_monotone(old(self)),
            decreases len - i,
        {
            let ghost prev = *self;
            if let Err(e) = self.record_read(tickets[i], read_ticket) {
                proof {
                    Self::lemma_pin_monotone_trans(
                        &old(self).monitor,
                        &prev.monitor,
                        &self.monitor,
                    );
                }
                return Err(e);
            }
            proof {
                Self::lemma_pin_monotone_trans(&old(self).monitor, &prev.monitor, &self.monitor);
            }
            i += 1;
        }
        Ok(())
    }

    /// Non-blocking poll advancing CUDA events, `io_uring` CQEs, RDMA CQEs, and TCP control frames.
    pub fn poll(&mut self) -> (r: Result<DriverPollReport, DriverError>)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).pin_shares_monotone(old(self)),
    {
        let mut report = DriverPollReport::empty();
        let ghost m0 = self.monitor;
        if let Err(e) = self.cuda.poll(&mut self.monitor, &mut self.mirror, &mut report) {
            proof {
                self.nvme.lemma_preserve_monotone(&m0, &self.monitor);
                self.rdma.lemma_preserve_monotone(&m0, &self.monitor);
                self.lemma_preserve_regions_locs_unchanged(old(self));
            }
            return Err(e);
        }
        let ghost m1 = self.monitor;
        proof {
            self.nvme.lemma_preserve_monotone(&m0, &self.monitor);
            self.rdma.lemma_preserve_monotone(&m0, &self.monitor);
        }
        self.nvme.poll(&mut self.monitor, &mut self.mirror, &mut report);
        let ghost m2 = self.monitor;
        proof {
            self.cuda.lemma_preserve_monotone(&m1, &self.monitor);
            self.rdma.lemma_preserve_monotone(&m1, &self.monitor);
            Self::lemma_pin_monotone_trans(&m0, &m1, &self.monitor);
        }
        let rdma_res = self.rdma.poll(&mut self.monitor, &mut self.mirror, &mut report);
        proof {
            self.cuda.lemma_preserve_monotone(&m2, &self.monitor);
            self.nvme.lemma_preserve_monotone(&m2, &self.monitor);
            self.lemma_preserve_regions_locs_unchanged(old(self));
            Self::lemma_pin_monotone_trans(&m0, &m2, &self.monitor);
        }
        match rdma_res {
            Ok(()) => Ok(report),
            Err(e) => Err(e),
        }
    }

    /// Explicit deterministic teardown: CUDA events/streams -> RDMA QPs/MWs/MRs -> NVMe -> slabs.
    pub fn shutdown(self) {
        let Self {
            monitor,
            local_regions: _,
            next_alloc_id: _,
            mirror,
            host_slabs,
            ro_slab_host,
            tier_first_slot: _,
            tier_num_slots: _,
            cuda,
            nvme,
            rdma,
        } = self;
        cuda.shutdown();
        rdma.shutdown();
        nvme.shutdown();
        let _ = host_slabs;
        let _ = ro_slab_host;
        let _ = mirror;
        let _ = monitor;
    }

    // -----------------------------------------------------------------------
    // Read-Only Inspection APIs
    // -----------------------------------------------------------------------
    pub fn node_id(&self) -> (n: NodeId) {
        self.monitor.node_id()
    }

    pub fn slot_state(&self, slot: SlotId) -> (r: Result<SlotState, DriverError>)
        requires
            self.well_formed(),
    {
        match self.monitor.slot_state(slot) {
            Ok(s) => Ok(s),
            Err(e) => Err(map_monitor_err(e)),
        }
    }

    /// Obtain a cloneable lock-free `Arc<[AtomicU8]>` mirror handle for O(1) `BlockRef::state`.
    pub fn slot_state_view(&self) -> SlotStateView {
        self.mirror.view()
    }

    pub fn locate(&self, key: ScopedKey) -> Vec<(TierId, SlotId)>
        requires
            self.well_formed(),
    {
        self.monitor.locate(key)
    }

    pub fn tier_stats(&self, arena: ArenaId, tier: TierId) -> (r: Result<TierStats, DriverError>)
        requires
            self.well_formed(),
    {
        let td = match self.monitor.tier_descriptor(tier) {
            Ok(d) => d,
            Err(e) => return Err(map_monitor_err(e)),
        };
        if td.arena.0 != arena.0 {
            return Err(DriverError::InvalidArgument);
        }
        match self.monitor.tier_stats(tier) {
            Ok(s) => Ok(s),
            Err(e) => Err(map_monitor_err(e)),
        }
    }

    pub fn tenant_usage(&self, tenant: TenantId, arena: ArenaId, tier: TierId) -> u32
        requires
            self.well_formed(),
    {
        self.monitor.tenant_usage(tenant, arena, tier)
    }

    pub fn snapshot_resident(&self, arena: ArenaId, tier: TierId) -> (r: Result<
        Vec<ResidentSlot>,
        DriverError,
    >)
        requires
            self.well_formed(),
    {
        let td = match self.monitor.tier_descriptor(tier) {
            Ok(d) => d,
            Err(e) => return Err(map_monitor_err(e)),
        };
        if td.arena.0 != arena.0 {
            return Err(DriverError::InvalidArgument);
        }
        let t_idx = tier.0 as usize;
        let first = self.tier_first_slot[t_idx];
        let count = self.tier_num_slots[t_idx];
        let mut out: Vec<ResidentSlot> = Vec::new();
        let mut k: u32 = 0;
        while k < count
            invariant
                k <= count,
                self.well_formed(),
            decreases count - k,
        {
            if let Some(raw_id) = first.checked_add(k) {
                let sid = SlotId(raw_id);
                if let (Ok(st), Ok(meta)) = (
                    self.monitor.slot_state(sid),
                    self.monitor.slot_meta(sid),
                ) {
                    if !matches!(st, SlotState::Empty) {
                        out.push(
                            ResidentSlot {
                                slot: sid,
                                key: meta.key,
                                tier: meta.tier,
                                state: st,
                                version: meta.version,
                                pinned: meta.active_local_pins > 0 || meta.active_fenced_leases > 0,
                            },
                        );
                    }
                }
            }
            k += 1;
        }
        Ok(out)
    }

    pub fn has_reclaimable_in_flight(&self, arena: ArenaId, tier: TierId) -> (r: Result<
        bool,
        DriverError,
    >)
        requires
            self.well_formed(),
    {
        let td = match self.monitor.tier_descriptor(tier) {
            Ok(d) => d,
            Err(e) => return Err(map_monitor_err(e)),
        };
        if td.arena.0 != arena.0 {
            return Err(DriverError::InvalidArgument);
        }
        let t_idx = tier.0 as usize;
        let first = self.tier_first_slot[t_idx];
        let count = self.tier_num_slots[t_idx];
        let mut k: u32 = 0;
        while k < count
            invariant
                k <= count,
                self.well_formed(),
            decreases count - k,
        {
            if let Some(raw_id) = first.checked_add(k) {
                let sid = SlotId(raw_id);
                if let Ok(SlotState::Draining) = self.monitor.slot_state(sid) {
                    if self.monitor.is_slot_reclaimable(sid) {
                        return Ok(true);
                    }
                }
            }
            k += 1;
        }
        Ok(false)
    }

    /// Return the base `HostAddr` of a host-backed `ReadOnlySlab` (for GPU UVA gather kernels).
    pub fn ro_slab_host_addr(&self, slab_id: SlabId) -> (r: Result<HostAddr, DriverError>)
        requires
            self.well_formed(),
    {
        let idx = slab_id.0 as usize;
        if idx >= self.ro_slab_host.len() {
            return Err(DriverError::InvalidArgument);
        }
        match &self.ro_slab_host[idx] {
            Some(b) => Ok(b.slab.base_addr()),
            None => Err(DriverError::InvalidArgument),
        }
    }
}

} // verus!
