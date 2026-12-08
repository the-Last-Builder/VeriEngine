use super::nvme_storage::nvme_tier;
#[cfg(verus_only)]
use super::nvme_storage::nvme_tier_spec;
use super::{ArenaMeta, ArenaProbe, CacheEngine, NvmeStorage};
use crate::backends::host::HostBackend;
#[cfg(feature = "nvme")]
use crate::backends::nvme::NvmeBackend;
#[cfg(feature = "rdma")]
use crate::backends::rdma::peer::PeerSession;
use crate::backends::DeviceBackend;
use crate::frame::STATE_PUBLISHED;
use crate::kernel::CacheCore;
use crate::spec::{ArenaId, FrameId, ObjectKey, ScopedKey, Ticket, TierId, VersionId};
#[cfg(feature = "rdma")]
use transfer::rdma::ProtectionDomain;
use transfer::transport::ByteTransport;
use vstd::prelude::*;

verus! {

impl<T: ByteTransport, D: DeviceBackend> CacheEngine<T, D> {
    pub fn core(&self) -> (core: &CacheCore)
        ensures
            *core == self.core_spec(),
    {
        &self.core
    }

    pub fn hosts(&self) -> (hosts: &[HostBackend])
        ensures
            hosts@ == self.hosts_spec()@,
    {
        self.hosts.as_slice()
    }

    pub fn host(&self) -> Option<&HostBackend> {
        if self.hosts.len() > 0 {
            Some(&self.hosts[0])
        } else {
            None
        }
    }

    pub fn host_for_arena(&self, arena: ArenaId) -> Option<&HostBackend> {
        let mut i: usize = 0;
        while i < self.hosts.len()
            invariant
                i <= self.hosts@.len(),
            decreases self.hosts@.len() - i,
        {
            if self.hosts[i].arena_id().0 == arena.0 {
                return Some(&self.hosts[i]);
            }
            i += 1;
        }
        None
    }

    pub fn devices(&self) -> (devices: &[D])
        ensures
            devices@ == self.devices_spec()@,
    {
        self.devices.as_slice()
    }

    pub fn device(&self) -> (r: Option<&D>)
        ensures
            match r {
                Some(device) => self.device_spec() == Some(*device),
                None => self.device_spec() is None,
            },
    {
        if self.devices.len() > 0 {
            Some(&self.devices[0])
        } else {
            None
        }
    }

    pub fn device_for_arena(&self, arena: ArenaId) -> Option<&D> {
        let mut i: usize = 0;
        while i < self.devices.len()
            invariant
                i <= self.devices@.len(),
            decreases self.devices@.len() - i,
        {
            if self.devices[i].device_arena_id().0 == arena.0 {
                return Some(&self.devices[i]);
            }
            i += 1;
        }
        None
    }

    pub fn cuda(&self) -> (r: Option<&D>)
        ensures
            match r {
                Some(device) => self.device_spec() == Some(*device),
                None => self.device_spec() is None,
            },
    {
        self.device()
    }

    pub fn nvme_storage(&self) -> (r: &NvmeStorage)
        ensures
            *r == self.nvme_spec(),
    {
        &self.nvme
    }

    #[cfg(feature = "nvme")]
    pub fn nvme(&self) -> Option<&NvmeBackend> {
        if self.nvme.len() > 0 {
            Some(&self.nvme[0])
        } else {
            None
        }
    }

    #[cfg(feature = "nvme")]
    pub fn nvme_for_arena(&self, arena: ArenaId) -> Option<&NvmeBackend> {
        let mut i: usize = 0;
        while i < self.nvme.len()
            invariant
                i <= self.nvme@.len(),
            decreases self.nvme@.len() - i,
        {
            if self.nvme[i].arena_id().0 == arena.0 {
                return Some(&self.nvme[i]);
            }
            i += 1;
        }
        None
    }

    pub fn arenas(&self) -> (arenas: &[ArenaMeta])
        ensures
            arenas@ == self.arenas_spec()@,
    {
        self.arenas.as_slice()
    }

    pub fn arena_meta(&self, arena: ArenaId) -> Option<ArenaMeta> {
        let mut i: usize = 0;
        while i < self.arenas.len()
            invariant
                i <= self.arenas@.len(),
            decreases self.arenas@.len() - i,
        {
            if self.arenas[i].id.0 == arena.0 {
                return Some(self.arenas[i]);
            }
            i += 1;
        }
        None
    }

    pub fn host_tier(&self) -> Option<TierId> {
        if self.hosts.len() > 0 {
            Some(self.hosts[0].tier_id())
        } else {
            None
        }
    }

    pub fn gpu_tier(&self) -> Option<TierId> {
        self.device_tier()
    }

    pub fn device_tier(&self) -> Option<TierId> {
        if self.devices.len() > 0 {
            Some(self.devices[0].device_tier_id())
        } else {
            None
        }
    }

    pub fn nvme_tier(&self) -> (t: Option<TierId>)
        ensures
            t == nvme_tier_spec(&self.nvme_spec()),
    {
        nvme_tier(&self.nvme)
    }

    /// Probe `(arena, key)` across all 3 canonical local slots `[Gpu, Dram, Nvme]`
    /// returning `(FrameId, frame_state, VersionId)` per occupied slot.
    pub fn probe(&self, arena: ArenaId, key: ObjectKey) -> ArenaProbe
        requires
            self.well_formed(),
    {
        let meta = self.arena_meta(arena);
        let mut gpu = None;
        let mut dram = None;
        let mut nvme = None;
        let mut published_version = None;
        if let Some(m) = meta {
            if let Some(gt) = m.gpu_tier {
                if let Some((f, v)) = self.core.lookup_tier(key, gt) {
                    let st = self.core.frame_state(f).unwrap_or(STATE_PUBLISHED);
                    gpu = Some((f, st, v));
                    if st == STATE_PUBLISHED && published_version.is_none() {
                        published_version = Some(v);
                    }
                }
            }
            if let Some(dt) = m.dram_tier {
                if let Some((f, v)) = self.core.lookup_tier(key, dt) {
                    let st = self.core.frame_state(f).unwrap_or(STATE_PUBLISHED);
                    dram = Some((f, st, v));
                    if st == STATE_PUBLISHED && published_version.is_none() {
                        published_version = Some(v);
                    }
                }
            }
            if let Some(nt) = m.nvme_tier {
                if let Some((f, v)) = self.core.lookup_tier(key, nt) {
                    let st = self.core.frame_state(f).unwrap_or(STATE_PUBLISHED);
                    nvme = Some((f, st, v));
                    if st == STATE_PUBLISHED && published_version.is_none() {
                        published_version = Some(v);
                    }
                }
            }
        }
        ArenaProbe { arena, gpu, dram, nvme, published_version }
    }

    /// Look up `key` on one registered `tier`.
    pub fn lookup_tier(&self, key: ObjectKey, tier: TierId) -> (r: Option<(FrameId, VersionId)>)
        requires
            self.well_formed(),
        ensures
            r matches Some((f, version)) ==> {
                let arena = self.core_spec().catalog_spec().tier_arena_spec(tier);
                let ls = self.core_spec().catalog_spec().tier_local_slot_spec(tier) as int;
                let scoped = ScopedKey::new(arena, key);
                &&& tier.valid(self.core_spec().tiers_spec().len())
                &&& f.0 < self.core_spec().frames_spec().metas_spec().len()
                &&& self.core_spec().frames_spec().meta(f).state == STATE_PUBLISHED
                &&& self.core_spec().frames_spec().frame(f).tier == tier
                &&& self.core_spec().frames_spec().frame(f).bound_key == Some(key)
                &&& self.core_spec().frames_spec().frame(f).bound_version == Some(version)
                &&& self.core_spec().catalog_spec().slot(scoped, ls) == Some(f)
            },
    {
        self.core.lookup_tier(key, tier)
    }

    /// Look up `key` within `arena` across `priority`, returning `(frame, tier, version)`
    /// for the first hit.
    pub fn lookup_best(&self, arena: ArenaId, key: ObjectKey, priority: &[TierId]) -> (r: Option<
        (FrameId, TierId, VersionId),
    >)
        requires
            self.well_formed(),
    {
        self.core.lookup_best(arena, key, priority)
    }

    /// Return the current lifecycle state of `frame` (`STATE_EMPTY..STATE_DRAINING`).
    pub fn frame_state(&self, frame: FrameId) -> Option<u8>
        requires
            self.well_formed(),
    {
        self.core.frame_state(frame)
    }

    /// Return `true` if `ticket` has already been retired/confirmed on its timeline.
    pub fn is_ticket_confirmed(&self, ticket: Ticket) -> bool
        requires
            self.well_formed(),
    {
        !ticket.is_none() && self.core.timelines().contains_ticket(ticket)
            && self.core.timelines().is_retired(ticket)
    }

    pub fn gpu_frame_slice(&self, frame: FrameId) -> (s: Option<D::Slice<'_>>)
        requires
            self.well_formed(),
    {
        self.device_frame_slice(frame)
    }

    pub fn device_frame_slice(&self, frame: FrameId) -> (s: Option<D::Slice<'_>>)
        requires
            self.well_formed(),
    {
        let mut i: usize = 0;
        while i < self.devices.len()
            invariant
                i <= self.devices@.len(),
                self.well_formed(),
            decreases self.devices@.len() - i,
        {
            if self.devices[i].owns_device_frame(frame) {
                proof {
                    self.devices[i as int].lemma_device_layout(&self.core);
                }
                return self.devices[i].device_frame_slice(frame);
            }
            i += 1;
        }
        None
    }
}

#[cfg(feature = "rdma")]
impl<T: ByteTransport, D: DeviceBackend> CacheEngine<T, D> {
    pub fn peer(&self, peer_idx: usize) -> (r: Option<&PeerSession<T>>)
        ensures
            match r {
                Some(peer) => peer_idx < self.peers_spec().len() && *peer
                    == self.peers_spec()[peer_idx as int],
                None => peer_idx >= self.peers_spec().len(),
            },
    {
        if peer_idx < self.peers.len() {
            Some(&self.peers[peer_idx])
        } else {
            None
        }
    }

    pub fn peer_node(&self, peer_idx: usize) -> Option<u64> {
        let peer = self.peer(peer_idx)?;
        Some(peer.rdma.peer_node())
    }

    pub fn peer_window_free_count(&self, peer_idx: usize) -> Option<usize> {
        let peer = self.peer(peer_idx)?;
        Some(peer.rdma.window_pool.free_count())
    }

    pub fn peer_window_capacity(&self, peer_idx: usize) -> Option<usize> {
        let peer = self.peer(peer_idx)?;
        Some(peer.rdma.window_pool.capacity())
    }

    pub fn peer_active_lease_count(&self, peer_idx: usize) -> Option<usize> {
        let peer = self.peer(peer_idx)?;
        Some(peer.rdma.active_lease_count())
    }

    pub fn peer_max_rd_atomic(&self, peer_idx: usize) -> Option<u8> {
        let peer = self.peer(peer_idx)?;
        Some(peer.rdma.qp.effective_max_rd_atomic_exec())
    }

    pub fn peer_pd_id(&self, peer_idx: usize) -> Option<usize> {
        let peer = self.peer(peer_idx)?;
        Some(peer.rdma.qp.protection_domain().runtime_id())
    }

    pub fn peer_protection_domain(&self, peer_idx: usize) -> Option<&ProtectionDomain> {
        let peer = self.peer(peer_idx)?;
        Some(peer.rdma.qp.protection_domain())
    }

    pub fn peer_pending_grant_count(&self, peer_idx: usize) -> Option<usize> {
        let peer = self.peer(peer_idx)?;
        Some(peer.pending_outbound_grants.len())
    }

    pub fn peer_next_grant_tag(&self, peer_idx: usize) -> Option<u64> {
        let peer = self.peer(peer_idx)?;
        Some(peer.next_grant_tag)
    }
}

} // verus!
