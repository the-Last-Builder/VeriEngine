#[cfg(verus_only)]
use super::nvme_storage::nvme_well_formed;
#[cfg(verus_only)]
use super::{devices_well_formed, hosts_well_formed};
use super::{CacheEngine, NvmeStorage};
use crate::backends::host::HostBackend;
#[cfg(feature = "rdma")]
use crate::backends::rdma::peer::PeerSession;
#[cfg(feature = "rdma")]
use crate::backends::rdma::pull::PullTarget;
use crate::backends::{DeviceBackend, DeviceSlice, DeviceStream};
use crate::kernel::CacheCore;
use crate::spec::TimelineId;
#[cfg(feature = "rdma")]
use crate::spec::{CoreError, TierId};
use crate::timeline::TimelineKind;
#[cfg(feature = "rdma")]
use transfer::{rdma, transport::ByteTransport};
use transfer_core::transport::ByteTransport as CoreByteTransport;
use vstd::prelude::*;

verus! {

/// Read-only check whether `timeline` can be bound to `stream` without mutating `streams`.
pub(super) fn can_bind_caller_device_stream<S: DeviceStream>(
    streams: &[Option<u64>],
    timeline: TimelineId,
    stream: &S,
) -> bool {
    let index = timeline as usize;
    if index < streams.len() {
        if let Some(bound) = streams[index] {
            return bound == stream.runtime_id();
        }
    }
    true
}

/// Retain the issuing stream for each used caller timeline until the engine is dropped.
pub(super) fn bind_caller_device_stream<S: DeviceStream>(
    streams: &mut Vec<Option<u64>>,
    timeline: TimelineId,
    stream: &S,
) -> bool {
    let index = timeline as usize;
    while streams.len() <= index
        decreases index + 1 - streams.len(),
    {
        streams.push(None);
    }
    let id = stream.runtime_id();
    if let Some(bound) = streams[index] {
        return bound == id;
    }
    streams.set(index, Some(id));
    true
}

pub(super) fn owns_caller_device_timeline<S: DeviceStream>(
    streams: &[Option<u64>],
    timeline: TimelineId,
    stream: &S,
) -> bool {
    let index = timeline as usize;
    index < streams.len() && streams[index] == Some(stream.runtime_id())
}

pub(super) fn device_slices_cover_frame<S: DeviceSlice>(
    slices: &[S],
    frame_len: Option<usize>,
) -> bool
    requires
        forall|i: int| 0 <= i < slices.len() ==> (#[trigger] slices[i]).well_formed(),
{
    let Some(mut remaining) = frame_len else {
        return false;
    };
    let mut i = 0;
    while i < slices.len()
        invariant
            i <= slices.len(),
            forall|j: int| 0 <= j < slices.len() ==> (#[trigger] slices[j]).well_formed(),
        decreases slices.len() - i,
    {
        let len = slices[i].len();
        if len == 0 || len > remaining {
            return false;
        }
        remaining -= len;
        i += 1;
    }
    i != 0 && remaining == 0
}

pub(crate) fn matches_backends<D: DeviceBackend>(
    core: &CacheCore,
    hosts: &[HostBackend],
    devices: &[D],
    nvme: &NvmeStorage,
) -> bool
    requires
        core.well_formed(),
        forall|h: int| 0 <= h < hosts.len() ==> (#[trigger] hosts[h]).well_formed(core),
        forall|d: int| 0 <= d < devices.len() ==> (#[trigger] devices[d]).well_formed(core),
        nvme_well_formed(nvme, core),
{
    let kinds = core.timelines().kinds();
    if core.runtime_id().is_none() {
        return false;
    }
    let mut hi: usize = 0;
    while hi < hosts.len()
        invariant
            hi <= hosts.len(),
            core.well_formed(),
            forall|h: int| 0 <= h < hosts.len() ==> (#[trigger] hosts[h]).well_formed(core),
        decreases hosts.len() - hi,
    {
        let host = &hosts[hi];
        let ht = host.timeline as usize;
        if host.core_id != core.runtime_id() || ht >= kinds.len()
            || !matches!(kinds[ht], TimelineKind::Host) || !core.matches_slab(
            host.tier,
            host.first_frame,
            host.num_frames,
            host.buffer.slot_len_val() as u64,
        ) {
            return false;
        }
        hi += 1;
    }
    let mut di: usize = 0;
    while di < devices.len()
        invariant
            di <= devices.len(),
            core.well_formed(),
            forall|h: int| 0 <= h < hosts.len() ==> (#[trigger] hosts[h]).well_formed(core),
            forall|d: int| 0 <= d < devices.len() ==> (#[trigger] devices[d]).well_formed(core),
        decreases devices.len() - di,
    {
        let c = &devices[di];
        let arena = c.device_arena_id();
        let mut found_match = false;
        let mut hj: usize = 0;
        while hj < hosts.len()
            invariant
                hj <= hosts.len(),
                core.well_formed(),
                c.well_formed(core),
                forall|h: int| 0 <= h < hosts.len() ==> (#[trigger] hosts[h]).well_formed(core),
            decreases hosts.len() - hj,
        {
            if hosts[hj].arena_id().0 == arena.0 {
                if !c.matches_core_host(core, &hosts[hj]) {
                    return false;
                }
                found_match = true;
            }
            hj += 1;
        }
        if !found_match && c.has_pinned_host() {
            return false;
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
                nvme_well_formed(nvme, core),
                forall|h: int| 0 <= h < hosts.len() ==> (#[trigger] hosts[h]).well_formed(core),
            decreases nvme@.len() - ni,
        {
            let n = &nvme[ni];
            let nt = n.timeline as usize;
            if n.core_id != core.runtime_id() || nt >= kinds.len()
                || !matches!(kinds[nt], TimelineKind::IoUring) || !core.matches_slab(
                n.tier,
                n.first_frame,
                n.num_frames,
                n.file.slot_len_val(),
            ) {
                return false;
            }
            let mut hk: usize = 0;
            while hk < hosts.len()
                invariant
                    hk <= hosts.len(),
                decreases hosts.len() - hk,
            {
                if hosts[hk].arena_id().0 == n.arena_id().0 && hosts[hk].buffer.alignment() % (
                transfer::nvme::DIRECT_IO_ALIGNMENT as usize) != 0 {
                    return false;
                }
                hk += 1;
            }
            ni += 1;
        }
    }
    true
}

pub(crate) fn is_caller_device_timeline<D: DeviceBackend>(
    core: &CacheCore,
    timeline: TimelineId,
    stream: &D::Stream,
) -> (r: bool)
    ensures
        r ==> timeline < core.timelines_spec().kinds_spec().len()
            && core.timelines_spec().kinds_spec()[timeline as int] == stream.timeline_kind_spec()
            && !(stream.timeline_kind_spec() is Host) && !(stream.timeline_kind_spec() is IoUring)
            && !(stream.timeline_kind_spec() is RdmaQueuePair),
{
    D::is_caller_timeline(core, timeline, stream)
}

impl<T: CoreByteTransport, D: DeviceBackend> CacheEngine<T, D> {
    pub(crate) fn valid_configuration(&self) -> bool
        requires
            self.well_formed(),
    {
        if !matches_backends(&self.core, &self.hosts, &self.devices, &self.nvme) {
            return false;
        }
        #[cfg(feature = "rdma")]
        if self.peers.len() > 0 && !self.core.version_registry_enabled() {
            return false;
        }
        #[cfg(feature = "rdma")]
        {
            let mut i = 0;
            while i < self.peers.len()
                invariant
                    i <= self.peers@.len(),
                decreases self.peers@.len() - i,
            {
                let peer = &self.peers[i];
                if !self.matches_peer(peer) || peer.rdma.active_lease_count() != 0 {
                    return false;
                }
                let mut j = 0;
                while j < i
                    invariant
                        j <= i < self.peers@.len(),
                    decreases i - j,
                {
                    let existing = &self.peers[j];
                    if peer.rdma.timeline_id == existing.rdma.timeline_id || peer.rdma.peer_node
                        == existing.rdma.peer_node {
                        return false;
                    }
                    j += 1;
                }
                i += 1;
            }
        }
        true
    }
}

#[cfg(feature = "rdma")]
impl<T: ByteTransport, D: DeviceBackend> CacheEngine<T, D> {
    pub(crate) fn check_peer_ready(&self, peer_idx: usize) -> (r: Result<(), CoreError>)
        ensures
            peer_idx >= self.peers_spec().len() ==> r == Err(CoreError::InvalidArgument),
            r.is_ok() ==> peer_idx < self.peers_spec()@.len()
                && self.peers_spec()@[peer_idx as int].rdma_spec().qp_spec().state() is ReadyToSend,
    {
        if peer_idx >= self.peers.len() {
            return Err(CoreError::InvalidArgument);
        }
        if !self.peers[peer_idx].rdma.qp.is_ready_to_send() {
            return Err(CoreError::WouldConflict);
        }
        Ok(())
    }

    pub(crate) fn check_pull_target(&self, peer_idx: usize, tier: TierId, target: PullTarget) -> (r:
        Result<(), CoreError>)
        requires
            self.well_formed(),
            peer_idx < self.peers_spec().len(),
        ensures
            r.is_ok() ==> {
                &&& tier.valid(self.core_spec().tiers_spec().len())
                &&& self.core_spec().tier_frame_size_spec(tier) as u64 <= rdma::MAX_RDMA_MSG_LEN
                &&& self.peers_spec()[peer_idx as int].pull_tier_valid(tier, target)
            },
    {
        if tier.as_index() >= self.core.tier_count() {
            return Err(CoreError::InvalidArgument);
        }
        if self.core.registered_tier_frame_size(tier) as u64 > rdma::MAX_RDMA_MSG_LEN {
            return Err(CoreError::InvalidArgument);
        }
        let rdma = &self.peers[peer_idx].rdma;
        let slab = match target {
            PullTarget::Host => rdma.host_mr_for_tier(tier),
            PullTarget::GpuGdr => rdma.gpu_mr_for_tier(tier),
        };
        let Some(slab) = slab else {
            return Err(CoreError::UnsupportedTier);
        };
        if slab.tier.0 != tier.0 || !slab.mr.access_flags().local_write {
            return Err(CoreError::UnsupportedTier);
        }
        let is_gpu = slab.mr.gpu_device().is_some();
        match target {
            PullTarget::Host if is_gpu => Err(CoreError::UnsupportedTier),
            PullTarget::GpuGdr if !is_gpu => Err(CoreError::UnsupportedTier),
            _ => Ok(()),
        }
    }

    pub(crate) fn check_peer_pd(&self, peer_idx: usize, pd: &rdma::ProtectionDomain) -> (r: Result<
        (),
        CoreError,
    >)
        requires
            peer_idx < self.peers_spec().len(),
        ensures
            r.is_err() ==> r == Err(CoreError::InvalidArgument),
    {
        if self.peers[peer_idx].rdma.qp.protection_domain().runtime_id() != pd.runtime_id() {
            return Err(CoreError::InvalidArgument);
        }
        Ok(())
    }

    pub(crate) fn check_all_peers_ready(&self) -> Result<(), CoreError> {
        let mut i = 0;
        while i < self.peers.len()
            invariant
                i <= self.peers@.len(),
            decreases self.peers@.len() - i,
        {
            self.check_peer_ready(i)?;
            i += 1;
        }
        Ok(())
    }

    pub(crate) fn matches_peer(&self, peer: &PeerSession<T>) -> bool {
        let p = &peer.rdma;
        let tl = p.timeline_id as usize;
        let kinds = self.core.timelines().kinds();
        if tl >= kinds.len() {
            return false;
        }
        let kind = kinds[tl];
        p.core_id == self.core.runtime_id() && p.peer_node != self.core.node_id() as u64
            && p.peer_node == p.qp.peer_node() && peer.channel.local_node()
            == self.core.node_id() as u64 && peer.channel.peer_node() == p.peer_node
            && matches!(kind, TimelineKind::RdmaQueuePair { peer_node } if peer_node == p.peer_node)
    }
}

} // verus!
