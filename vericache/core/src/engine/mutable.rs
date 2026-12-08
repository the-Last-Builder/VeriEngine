#![cfg_attr(verus_only, verifier::loop_isolation(false))]
//! 5-state mutable (`STATE_MUTABLE`) allocation, transient-to-sealing
//! freezing, abort/reclaim, speculative `STATE_SEALING` read pinning, and
//! stream read-ticket recording across multi-arena Host, GPU, and NVMe tiers.
#[cfg(all(feature = "nvme", verus_only))]
use super::nvme_storage::{lemma_nvme_op_valid_facts, nvme_pair_disjoint, nvme_pairwise_disjoint};
#[cfg(verus_only)]
use super::nvme_storage::{lemma_preserve_nvme, nvme_timeline_distinct};
#[cfg(feature = "nvme")]
use super::nvme_storage::{nvme_index_for_arena, nvme_index_for_frame};
#[cfg(all(feature = "rdma", verus_only))]
use super::peer_storage::nvme_peer_pulls_disjoint;
#[cfg(verus_only)]
use super::peer_storage::{
    lemma_peer_pulls_untouched_not_checked_out_sealing, lemma_preserve_peer_storage,
    peer_storage_timeline_distinct,
};
use super::{CacheEngine, GpuLease, HostLease};
#[cfg(verus_only)]
use crate::backends::device::device_puts_untouched;
#[cfg(verus_only)]
use crate::backends::host::{lemma_core_transition_preserves_host, HostBackend};
#[cfg(verus_only)]
use crate::backends::{
    core_transition, fenced_shares_preserved, lemma_core_frames_separated,
    lemma_core_transition_no_event, lemma_core_transition_preserves_source, lemma_core_wf_facts,
    lemma_slab_frame_slot, lemma_slab_owns_tier_frame, source_fresh_for_ledger, CoreFootprint,
    VersionFootprint,
};
use crate::backends::{BackendResult, DeviceBackend, DeviceSlice, DeviceStream};
use crate::frame::*;
#[cfg(verus_only)]
use crate::kernel::CacheCore;
use crate::kernel::ReadLeaseHandle;
#[cfg(verus_only)]
use crate::provenance::{complete_receipts, replica_valid};
use crate::spec::*;
use transfer_core::context::*;
#[cfg(verus_only)]
use transfer_core::domain::EventSource;
use transfer_core::domain::TransferEvent;
#[cfg(verus_only)]
use transfer_core::memory::RdmaRegisterableSlab;
use transfer_core::transport::ByteTransport;
#[cfg(verus_only)]
use vericache_kernel::compose::*;
use vericache_kernel::spi::*;
use vstd::prelude::*;

verus! {

broadcast use {
    vstd::map::group_map_lemmas,
    vstd::imap::group_imap_lemmas,
    vstd::iset::group_iset_lemmas,
};

/// Descriptor returned when allocating a `STATE_MUTABLE` block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MutAlloc {
    pub frame: FrameId,
    pub tier: TierId,
    pub arena: ArenaId,
    pub slot_index: u32,
    pub addr: usize,
    pub frame_size: usize,
}

impl<T: ByteTransport, D: DeviceBackend> CacheEngine<T, D> {
    fn tier_for_mut_frame(&self, frame: FrameId) -> (r: Option<TierId>)
        requires
            self.well_formed(),
        ensures
            match r {
                Some(t) => frame.0 < self.core_spec().frames_spec().metas_spec().len()
                    && self.core_spec().frames_spec().frame(frame).tier == t,
                None => true,
            },
    {
        if frame.0 as usize >= self.core.frame_count() {
            return None;
        }
        if let Some(hi) = self.host_index_for_frame(frame) {
            proof {
                crate::backends::lemma_slab_frame_slot(
                    &self.core,
                    self.hosts@[hi as int].tier_spec(),
                    self.hosts@[hi as int].first_frame_spec(),
                    self.hosts@[hi as int].num_frames_spec(),
                    self.hosts@[hi as int].buffer_spec().space(),
                    frame,
                );
            }
            return Some(self.hosts[hi].tier_id());
        }
        if let Some(di) = self.device_index_for_frame(frame) {
            proof {
                self.devices@[di as int].lemma_device_layout(&self.core);
                self.devices@[di as int].lemma_frame_ownership(frame);
                crate::backends::lemma_slab_frame_slot(
                    &self.core,
                    self.devices@[di as int].device_tier_spec(),
                    self.devices@[di as int].device_first_frame_spec(),
                    self.devices@[di as int].device_num_frames_spec(),
                    self.devices@[di as int].buffer_spec().reg_space(),
                    frame,
                );
            }
            return Some(self.devices[di].device_tier_id());
        }
        #[cfg(feature = "nvme")]
        if let Some(ni) = nvme_index_for_frame(&self.nvme, frame) {
            proof {
                crate::backends::lemma_slab_frame_slot(
                    &self.core,
                    self.nvme@[ni as int].tier_spec(),
                    self.nvme@[ni as int].first_frame_spec(),
                    self.nvme@[ni as int].num_frames_spec(),
                    self.nvme@[ni as int].file_spec().space(),
                    frame,
                );
            }
            return Some(self.nvme[ni].tier);
        }
        None
    }

    /// Allocate an anonymous `STATE_MUTABLE` Host-DRAM block in `arena`.
    pub fn alloc_mut_host(&mut self, arena: ArenaId) -> (r: BackendResult<MutAlloc>)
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
            r matches Ok(m) ==> m.frame.0 < final(self).core_spec().frames_spec().metas_spec().len()
                && final(self).core_spec().frames_spec().meta(m.frame).state == STATE_MUTABLE
                && m.arena == arena,
    {
        hide(CacheCore::well_formed);
        let Some(hi) = self.host_index_for_arena(arena) else {
            return Err(CoreError::UnsupportedTier);
        };
        let tier = self.hosts[hi].tier_id();
        let ghost before = self.core;
        let frame = self.core.begin_mut(tier)?;
        proof {
            lemma_core_wf_facts(&self.core);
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
            lemma_slab_owns_tier_frame(
                &self.core,
                tier,
                self.hosts@[hi as int].first_frame,
                self.hosts@[hi as int].num_frames,
                self.hosts@[hi as int].buffer.space(),
                frame,
            );
            if self.core.has_version_registry() {
                assert(self.core.all_versions_bound()) by {
                    reveal(FrameTable::same_directory);
                }
            }
        }
        let slice = self.hosts[hi].frame_slice(frame);
        let slot_index = self.hosts[hi].slot_index_of(frame);
        Ok(MutAlloc { frame, tier, arena, slot_index, addr: slice.addr(), frame_size: slice.len() })
    }

    /// Allocate an anonymous `STATE_MUTABLE` GPU-VRAM block in `arena`.
    pub fn alloc_mut_gpu(&mut self, arena: ArenaId) -> (r: BackendResult<MutAlloc>)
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
            r matches Ok(m) ==> m.frame.0 < final(self).core_spec().frames_spec().metas_spec().len()
                && final(self).core_spec().frames_spec().meta(m.frame).state == STATE_MUTABLE
                && m.arena == arena,
    {
        hide(CacheCore::well_formed);
        let Some(di) = self.device_index_for_arena(arena) else {
            return Err(CoreError::UnsupportedTier);
        };
        let tier = self.devices[di].device_tier_id();
        let ghost before = self.core;
        let frame = self.core.begin_mut(tier)?;
        proof {
            lemma_core_wf_facts(&self.core);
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
            self.devices@[di as int].lemma_device_layout(&self.core);
            lemma_slab_owns_tier_frame(
                &self.core,
                self.devices@[di as int].device_tier_spec(),
                self.devices@[di as int].device_first_frame_spec(),
                self.devices@[di as int].device_num_frames_spec(),
                self.devices@[di as int].buffer_spec().reg_space(),
                frame,
            );
            self.devices@[di as int].lemma_frame_ownership(frame);
            if self.core.has_version_registry() {
                assert(self.core.all_versions_bound()) by {
                    reveal(FrameTable::same_directory);
                }
            }
        }
        let Some(slice) = self.devices[di].device_frame_slice(frame) else {
            proof {
                assert(false);
            }
            return Err(CoreError::UnsupportedTier);
        };
        let slot_index = (frame.0 - self.devices[di].device_first_frame().0) as u32;
        Ok(
            MutAlloc {
                frame,
                tier,
                arena,
                slot_index,
                addr: slice.device_addr(),
                frame_size: slice.len(),
            },
        )
    }

    /// Allocate an anonymous `STATE_MUTABLE` block on `tier` (Host DRAM or GPU VRAM).
    pub fn alloc_mut(&mut self, tier: TierId) -> (r: BackendResult<MutAlloc>)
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
    {
        if let Some(hi) = self.host_index_for_tier(tier) {
            let arena = self.hosts[hi].arena_id();
            return self.alloc_mut_host(arena);
        }
        if let Some(di) = self.device_index_for_tier(tier) {
            let arena = self.devices[di].device_arena_id();
            return self.alloc_mut_gpu(arena);
        }
        Err(CoreError::UnsupportedTier)
    }

    /// Free an unpublished `STATE_MUTABLE` frame back to `STATE_EMPTY` or `STATE_DRAINING`
    /// gated by `fence_ticket` (for Observed Reclamation of unsealed blocks).
    pub fn free_mut(&mut self, frame: FrameId, fence_ticket: Ticket) -> (r: BackendResult<bool>)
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
    {
        hide(CacheCore::well_formed);
        let Some(tier) = self.tier_for_mut_frame(frame) else {
            return Err(CoreError::InvalidArgument);
        };
        if !fence_ticket.is_none() {
            proof {
                lemma_core_wf_facts(&self.core);
            }
            if !self.core.timelines().contains_ticket(fence_ticket) {
                return Err(CoreError::InvalidArgument);
            }
        }
        let ghost before = self.core;
        let reclaimed = self.core.free_mut(frame, tier, fence_ticket)?;
        proof {
            lemma_core_wf_facts(&before);
            lemma_core_wf_facts(&self.core);
            let fp = CoreFootprint {
                touched_in_flight_frames: ISet::empty().insert(frame),
                ..CoreFootprint::preserve_all(None, None)
            };
            assert(core_transition(&before, &self.core, fp)) by {
                reveal(core_transition);
                reveal(FrameTable::same_directory);
            }
            assert forall|d: int| 0 <= d < self.devices@.len() implies device_puts_untouched(
                (#[trigger] self.devices@[d]).pending_puts_spec(),
                &before,
                fp,
            ) by {
                let c = self.devices@[d];
                c.lemma_pending_put_model();
                let puts = c.pending_puts_spec();
                assert forall|i: int| 0 <= i < puts.len() implies (#[trigger] puts[i]).frame
                    != frame by {
                    c.lemma_pending_put_valid(&before, i);
                }
            }
            lemma_peer_pulls_untouched_not_checked_out_sealing(&self.peers, &before, fp);
            Self::lemma_preserve_siblings(
                &before,
                &self.core,
                fp,
                &self.hosts,
                &self.host_ctx,
                &self.devices,
                &self.nvme,
                &self.peers,
            );
            if self.core.has_version_registry() {
                assert(self.core.all_versions_bound()) by {
                    reveal(FrameTable::same_directory);
                }
            }
        }
        Ok(reclaimed)
    }

    /// Freeze a `STATE_MUTABLE` frame into `STATE_SEALING` under `(key, write_ticket)`,
    /// allocating a fresh monotonic `VersionId`.
    pub fn freeze_to_sealing(&mut self, frame: FrameId, key: ObjectKey, write_ticket: Ticket) -> (r:
        BackendResult<VersionId>)
        requires
            old(self).well_formed(),
            old(self).core_spec().timelines_spec().valid_ticket(write_ticket),
            write_ticket != Ticket::NONE && frame.0 < old(
                self,
            ).core_spec().frames_spec().metas_spec().len() ==> (old(
                self,
            ).core_spec().frames_spec().frame(frame).token is Some ==> (old(
                self,
            ).core_spec().frames_spec().frame(frame).frontier().last_writer matches Some(w) ==> (
            old(self).core_spec().citations().contains(w) || old(
                self,
            ).core_spec().timelines_spec().ticket_covers(write_ticket, w)))),
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).peers_spec() == old(self).peers_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            final(self).core_spec().spec_spec() == old(self).core_spec().spec_spec(),
    {
        hide(CacheCore::well_formed);
        let ghost before = self.core;
        let ver = self.core.freeze_to_sealing(frame, key, write_ticket)?;
        proof {
            lemma_core_wf_facts(&before);
            lemma_core_wf_facts(&self.core);
            let fp = CoreFootprint {
                touched_in_flight_frames: ISet::empty().insert(frame),
                ..CoreFootprint::preserve_all(None, None)
            };
            assert(core_transition(&before, &self.core, fp)) by {
                reveal(core_transition);
                reveal(FrameTable::same_directory);
            }
            assert forall|d: int| 0 <= d < self.devices@.len() implies device_puts_untouched(
                (#[trigger] self.devices@[d]).pending_puts_spec(),
                &before,
                fp,
            ) by {
                let c = self.devices@[d];
                c.lemma_pending_put_model();
                let puts = c.pending_puts_spec();
                assert forall|i: int| 0 <= i < puts.len() implies (#[trigger] puts[i]).frame
                    != frame by {
                    c.lemma_pending_put_valid(&before, i);
                }
            }
            #[cfg(feature = "nvme")]
            {
                assert forall|n: int| 0 <= n < self.nvme@.len() implies (
                #[trigger] self.nvme@[n]).pending_untouched(&before, fp) by {
                    let pending = self.nvme@[n].pending_transfers_spec();
                    assert forall|k: int| 0 <= k < pending.len() implies ((
                    #[trigger] pending[k]) matches Some(op)
                        ==> !fp.touched_in_flight_frames.contains(op.hop.dst_frame)) by {
                        if pending[k].is_some() {
                            lemma_nvme_op_valid_facts(&self.nvme@[n], &before, k);
                        }
                    }
                }
            }
            lemma_peer_pulls_untouched_not_checked_out_sealing(&self.peers, &before, fp);
            Self::lemma_preserve_siblings(
                &before,
                &self.core,
                fp,
                &self.hosts,
                &self.host_ctx,
                &self.devices,
                &self.nvme,
                &self.peers,
            );
            if self.core.has_version_registry() {
                assert(self.core.all_versions_bound()) by {
                    reveal(FrameTable::same_directory);
                }
            }
        }
        Ok(ver)
    }

    /// Abort an in-flight `STATE_SEALING` frame cleanly:
    /// - For an active `io_uring` NVMe op whose token is checked out, sets `aborted = true`
    ///   inside `InFlightNvmeOp` and returns `Ok(false)` (will reclaim on CQE).
    /// - For a parked `STATE_SEALING` frame not owned by an internal device `pending_puts`,
    ///   transitions to `STATE_EMPTY` (`Ok(true)`) or `STATE_DRAINING` (`Ok(false)`).
    #[cfg(feature = "nvme")]
    fn abort_nvme_in_flight_for_frame(&mut self, frame: FrameId) -> (r: bool)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).core_spec() == old(self).core_spec(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).peers_spec() == old(self).peers_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
    {
        hide(CacheCore::well_formed);
        let ni_opt = if let Some(ni) = nvme_index_for_frame(&self.nvme, frame) {
            Some(ni)
        } else if let Some(hi) = self.host_index_for_frame(frame) {
            nvme_index_for_arena(&self.nvme, self.hosts[hi].arena_id())
        } else {
            None
        };
        let Some(ni) = ni_opt else {
            return false;
        };
        let ghost old_nvme = self.nvme;
        let mut nvme = self.nvme.remove(ni);
        let aborted_op = nvme.abort_in_flight(frame, Ghost(&self.core));
        self.nvme.insert(ni, nvme);
        proof {
            assert(self.nvme@.len() == old_nvme@.len());
            assert forall|j: int| 0 <= j < self.nvme@.len() && j != ni as int implies (
            #[trigger] self.nvme@[j]) == old_nvme@[j] by {}
            assert(nvme_pairwise_disjoint(self.nvme@)) by {
                assert forall|i: int, j: int|
                    0 <= i < j < self.nvme@.len() implies nvme_pair_disjoint(
                    #[trigger] &self.nvme@[i],
                    #[trigger] &self.nvme@[j],
                ) by {
                    assert(nvme_pair_disjoint(&old_nvme@[i], &old_nvme@[j]));
                    assert forall|ka: int, kb: int|
                        0 <= ka < self.nvme@[i].pending_transfers_spec().len() && 0 <= kb
                            < self.nvme@[j].pending_transfers_spec().len() implies match (
                    #[trigger]
                        self.nvme@[i].pending_transfers_spec()[ka],
                        #[trigger] self.nvme@[j].pending_transfers_spec()[kb],
                    ) {
                        (Some(op_a), Some(op_b)) => op_a.hop.dst_frame != op_b.hop.dst_frame
                            && op_a.hop.src_lease.slot_spec() != op_b.hop.src_lease.slot_spec(),
                        _ => true,
                    } by {
                        assert(self.nvme@[i].pending_transfers_spec()[ka].is_some()
                            == old_nvme@[i].pending_transfers_spec()[ka].is_some());
                        assert(self.nvme@[j].pending_transfers_spec()[kb].is_some()
                            == old_nvme@[j].pending_transfers_spec()[kb].is_some());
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
                        if self.nvme@[n].pending_transfers_spec()[k].is_some() {
                            assert(old_nvme@[n].pending_transfers_spec()[k].is_some());
                            assert(self.nvme@[n].pending_transfers_spec()[k]->Some_0.hop
                                == old_nvme@[n].pending_transfers_spec()[k]->Some_0.hop);
                        }
                    }
                }
            }
            assert forall|a: int| 0 <= a < self.arenas@.len() implies ((
            #[trigger] self.arenas@[a]).nvme_tier matches Some(t) ==> exists|n: int|
                0 <= n < self.nvme@.len() && (#[trigger] self.nvme@[n]).tier_spec() == t
                    && self.nvme@[n].arena_spec() == self.arenas@[a].id
                    && self.core.frames_spec().tier_frame_size(t)
                    == self.arenas@[a].block_size) by {
                if let Some(t) = self.arenas@[a].nvme_tier {
                    let n = choose|n: int|
                        0 <= n < old_nvme@.len() && (#[trigger] old_nvme@[n]).tier_spec() == t
                            && old_nvme@[n].arena_spec() == self.arenas@[a].id
                            && self.core.frames_spec().tier_frame_size(t)
                            == self.arenas@[a].block_size;
                    assert(self.nvme@[n].tier_spec() == t);
                    assert(self.nvme@[n].arena_spec() == self.arenas@[a].id);
                }
            }
        }
        aborted_op
    }

    pub fn abort_sealing(&mut self, frame: FrameId, fence_ticket: Ticket) -> (r: BackendResult<
        bool,
    >)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).peers_spec() == old(self).peers_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            final(self).core_spec().spec_spec() == old(self).core_spec().spec_spec(),
    {
        hide(CacheCore::well_formed);
        let Some(tier) = self.tier_for_mut_frame(frame) else {
            return Err(CoreError::InvalidArgument);
        };
        if !fence_ticket.is_none() {
            proof {
                lemma_core_wf_facts(&self.core);
            }
            if !self.core.timelines().contains_ticket(fence_ticket) {
                return Err(CoreError::InvalidArgument);
            }
        }
        #[cfg(feature = "nvme")]
        if self.abort_nvme_in_flight_for_frame(frame) {
            return Ok(false);
        }
        let Some(meta) = self.core.frame_meta(frame) else {
            return Err(CoreError::InvalidArgument);
        };
        let lw_ticket = meta.last_write_ticket;
        if !lw_ticket.is_none() {
            let mut di: usize = 0;
            while di < self.devices.len()
                invariant
                    di <= self.devices@.len(),
                    forall|k: int|
                        0 <= k < di ==> (#[trigger] self.devices@[k]).timeline_id_spec()
                            != lw_ticket.timeline_id(),
                decreases self.devices@.len() - di,
            {
                if self.devices[di].timeline_id() == lw_ticket.timeline() {
                    return Err(CoreError::WouldConflict);
                }
                di += 1;
            }
        }
        let ghost before = self.core;
        let reclaimed = self.core.free_in_flight_parked(frame, tier, fence_ticket)?;
        proof {
            lemma_core_wf_facts(&before);
            lemma_core_wf_facts(&self.core);
            let fp = CoreFootprint {
                touched_in_flight_frames: ISet::empty().insert(frame),
                ..CoreFootprint::preserve_all(None, None)
            };
            assert(core_transition(&before, &self.core, fp)) by {
                reveal(core_transition);
                reveal(FrameTable::same_directory);
            }
            assert forall|d: int| 0 <= d < self.devices@.len() implies device_puts_untouched(
                (#[trigger] self.devices@[d]).pending_puts_spec(),
                &before,
                fp,
            ) by {
                let c = self.devices@[d];
                c.lemma_pending_put_model();
                let puts = c.pending_puts_spec();
                assert forall|i: int| 0 <= i < puts.len() implies (#[trigger] puts[i]).frame
                    != frame by {
                    c.lemma_pending_put_valid(&before, i);
                }
            }
            lemma_peer_pulls_untouched_not_checked_out_sealing(&self.peers, &before, fp);
            Self::lemma_preserve_siblings(
                &before,
                &self.core,
                fp,
                &self.hosts,
                &self.host_ctx,
                &self.devices,
                &self.nvme,
                &self.peers,
            );
            if self.core.has_version_registry() {
                assert(self.core.all_versions_bound()) by {
                    reveal(FrameTable::same_directory);
                }
            }
        }
        Ok(reclaimed)
    }

    /// Record an observed-reclamation read `ticket` on `frame` (`STATE_MUTABLE`,
    /// `STATE_SEALING`, or `STATE_PUBLISHED`).
    pub fn record_read_ticket(&mut self, frame: FrameId, ticket: Ticket) -> (r: BackendResult<()>)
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
    {
        hide(CacheCore::well_formed);
        proof {
            lemma_core_wf_facts(&self.core);
        }
        if ticket.is_none() || !self.core.timelines().contains_ticket(ticket) {
            return Err(CoreError::InvalidArgument);
        }
        let ghost before = self.core;
        self.core.record_read_ticket(frame, ticket)?;
        proof {
            lemma_core_wf_facts(&before);
            lemma_core_wf_facts(&self.core);
            assert(before.frames_spec().frame(frame).token is Some) by {
                reveal(CacheCore::well_formed);
            }
            let fp = CoreFootprint {
                touched_in_flight_frames: ISet::empty().insert(frame),
                ..CoreFootprint::preserve_all(None, None)
            };
            assert(core_transition(&before, &self.core, fp)) by {
                reveal(core_transition);
                reveal(FrameTable::same_directory);
            }
            Self::lemma_preserve_siblings_after_read_pin(
                &before,
                &self.core,
                frame,
                &self.hosts,
                &self.host_ctx,
                &self.devices,
                &self.nvme,
                &self.peers,
            );
        }
        Ok(())
    }

    /// Pin a Host-DRAM `frame` (supporting both `STATE_PUBLISHED` and parked `STATE_SEALING`).
    pub fn pin_host_by_frame(
        &mut self,
        Tracked(instance): Tracked<&TransferInstance>,
        Tracked(shares): Tracked<&mut ShareSource>,
        frame: FrameId,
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
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).peers_spec() == old(self).peers_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            final(self).core_spec().spec_spec() == old(self).core_spec().spec_spec(),
            final(shares).well_formed(),
            final(shares).id() == old(shares).id(),
            final(shares).node() == old(shares).node(),
    {
        hide(CacheCore::well_formed);
        let Some(hi) = self.host_index_for_frame(frame) else {
            return Err(CoreError::InvalidArgument);
        };
        let Some(meta) = self.core.frame_meta(frame) else {
            return Err(CoreError::InvalidArgument);
        };
        if meta.state == STATE_PUBLISHED {
            return self.acquire_lease_host_by_frame(Tracked(instance), Tracked(shares), frame);
        }
        if meta.state != STATE_SEALING {
            return Ok(None);
        }
        let ghost before = self.core;
        let (handle, cap) = match self.core.attach_sealing_read(
            frame,
            false,
            Tracked(instance),
            Tracked(shares),
        ) {
            Ok(pair) => pair,
            Err(CoreError::WouldConflict) => return Ok(None),
            Err(e) => return Err(e),
        };
        proof {
            lemma_core_wf_facts(&before);
            lemma_core_wf_facts(&self.core);
            assert(before.frames_spec().frame(frame).token is Some) by {
                reveal(CacheCore::well_formed);
            }
            let fp = CoreFootprint {
                touched_in_flight_frames: ISet::empty().insert(frame),
                ..CoreFootprint::preserve_all(None, None)
            };
            assert(core_transition(&before, &self.core, fp)) by {
                reveal(core_transition);
                reveal(FrameTable::same_directory);
                reveal(FrameTable::preserves_in_flight);
            }
            Self::lemma_preserve_siblings_after_read_pin(
                &before,
                &self.core,
                frame,
                &self.hosts,
                &self.host_ctx,
                &self.devices,
                &self.nvme,
                &self.peers,
            );
            crate::backends::lemma_slab_frame_slot(
                &self.core,
                self.hosts@[hi as int].tier,
                self.hosts@[hi as int].first_frame,
                self.hosts@[hi as int].num_frames,
                self.hosts@[hi as int].buffer.space(),
                frame,
            );
        }
        let slice = self.hosts[hi].frame_slice_owned(frame);
        let arena = self.hosts[hi].arena_id();
        let slot_index = self.hosts[hi].slot_index_of(frame);
        let host_addr = slice.addr();
        let frame_size = slice.len();
        let version = VersionId::NONE;
        Ok(
            Some(
                HostLease { handle, version, arena, slot_index, host_addr, frame_size, slice, cap },
            ),
        )
    }

    /// Pin a GPU-VRAM `frame` (supporting both `STATE_PUBLISHED` and parked `STATE_SEALING`).
    pub fn pin_gpu_by_frame(
        &mut self,
        Tracked(instance): Tracked<&TransferInstance>,
        Tracked(shares): Tracked<&mut ShareSource>,
        frame: FrameId,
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
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).peers_spec() == old(self).peers_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            final(self).core_spec().spec_spec() == old(self).core_spec().spec_spec(),
            final(shares).well_formed(),
            final(shares).id() == old(shares).id(),
            final(shares).node() == old(shares).node(),
    {
        hide(CacheCore::well_formed);
        let Some(di) = self.device_index_for_frame(frame) else {
            return Err(CoreError::InvalidArgument);
        };
        let Some(meta) = self.core.frame_meta(frame) else {
            return Err(CoreError::InvalidArgument);
        };
        if meta.state == STATE_PUBLISHED {
            return self.acquire_lease_gpu_by_frame(Tracked(instance), Tracked(shares), frame);
        }
        if meta.state != STATE_SEALING {
            return Ok(None);
        }
        let ghost before = self.core;
        let (handle, cap) = match self.core.attach_sealing_read(
            frame,
            false,
            Tracked(instance),
            Tracked(shares),
        ) {
            Ok(pair) => pair,
            Err(CoreError::WouldConflict) => return Ok(None),
            Err(e) => return Err(e),
        };
        proof {
            lemma_core_wf_facts(&before);
            lemma_core_wf_facts(&self.core);
            assert(before.frames_spec().frame(frame).token is Some) by {
                reveal(CacheCore::well_formed);
            }
            let fp = CoreFootprint {
                touched_in_flight_frames: ISet::empty().insert(frame),
                ..CoreFootprint::preserve_all(None, None)
            };
            assert(core_transition(&before, &self.core, fp)) by {
                reveal(core_transition);
                reveal(FrameTable::same_directory);
                reveal(FrameTable::preserves_in_flight);
            }
            Self::lemma_preserve_siblings_after_read_pin(
                &before,
                &self.core,
                frame,
                &self.hosts,
                &self.host_ctx,
                &self.devices,
                &self.nvme,
                &self.peers,
            );
            self.devices@[di as int].lemma_device_layout(&self.core);
        }
        let sync_point = self.devices[di].frame_sync_point(frame);
        let version = VersionId::NONE;
        Ok(Some(GpuLease { handle, version, frame, sync_point, cap }))
    }

    /// Prove that a parked frame whose `last_write_ticket` is retired has `read_admitted`
    /// under `core.citations()`.
    pub(super) proof fn lemma_parked_frame_read_admitted(core: &CacheCore, frame: FrameId)
        requires
            core.well_formed(),
            frame.0 < core.frames_spec().metas_spec().len(),
            core.frames_spec().frame(frame).token is Some,
            core.frames_spec().meta(frame).active_local_reads == 0,
            core.frames_spec().meta(frame).active_fenced_leases == 0,
            core.timelines_spec().retired(core.frames_spec().meta(frame).last_write_ticket),
        ensures
            slot_is_owned(
                core.frames_spec().frame(frame).token->Some_0,
                core.instance_id(),
                core.frames_spec().frame(frame).slot.loc,
            ),
            slot_frontier(core.frames_spec().frame(frame).token->Some_0)
                == core.frames_spec().frame(frame).frontier(),
            read_admitted(
                slot_frontier(core.frames_spec().frame(frame).token->Some_0),
                core.citations(),
            ),
            read_admitted(core.frames_spec().frame(frame).frontier(), core.citations()),
    {
        reveal(CacheCore::well_formed);
        let m = core.frames_spec().meta(frame);
        let g = core.frames_spec().frame(frame);
        let tl_tbl = core.timelines_spec();
        let led = core.ledger_spec()@;
        assert(core.frames_spec().valid_frame(frame, core.kernel_view()));
        assert(tl_tbl.well_formed(core.instance_id(), core.node(), &led));
        assert(m.valid_tickets(&tl_tbl));
        assert(m.ticket(4) == m.last_write_ticket);
        if let Some(w) = g.frontier().last_writer {
            if !core.citations().contains(w) {
                let lw = m.last_write_ticket;
                assert(lw != Ticket::NONE);
                assert(tl_tbl.valid_ticket(lw));
                assert(tl_tbl.issued(lw.timeline_id(), lw.sequence()));
                assert(lw.timeline_id() < tl_tbl.count_spec());
                assert(lw.sequence() <= tl_tbl.confirmed_seq_spec()[lw.timeline_id() as int]);
                if w == tl_tbl.events_spec()@[(lw.timeline_id(), lw.sequence())] {
                    assert(tl_tbl.events_spec()@.contains_key((lw.timeline_id(), lw.sequence())));
                    assert(tl_tbl.observed(
                        lw.timeline_id(),
                        lw.sequence(),
                        core.node(),
                        led.knows,
                    ));
                    assert(led.submitted.dom().contains(w));
                    assert(led.knows.set().contains((core.node(), w)));
                    assert(core.citations().contains(w));
                } else {
                    assert(tl_tbl.ticket_covers(lw, w));
                    let s = choose|s: u64|
                        1 <= s <= lw.sequence() && #[trigger] tl_tbl.events_spec()@[(
                            lw.timeline_id(),
                            s,
                        )] == w;
                    assert(tl_tbl.issued(lw.timeline_id(), s));
                    assert(tl_tbl.events_spec()@.contains_key((lw.timeline_id(), s)));
                    assert(s <= tl_tbl.confirmed_seq_spec()[lw.timeline_id() as int]);
                    assert(tl_tbl.observed(lw.timeline_id(), s, core.node(), led.knows));
                    assert(led.submitted.dom().contains(w));
                    assert(led.knows.set().contains((core.node(), w)));
                    assert(core.citations().contains(w));
                }
            }
        }
    }

    /// Prove that a parked frame whose tickets are either retired or covered by `prefix`
    /// on `timeline` has `write_admitted` under `allowed` (where `citations <= allowed` and
    /// `prefix_in(timeline, prefix_seq, allowed)`).
    pub(super) proof fn lemma_parked_frame_write_admitted(
        core: &CacheCore,
        frame: FrameId,
        allowed: ISet<TransferEvent>,
        timeline: Option<(TimelineId, u64)>,
    )
        requires
            core.well_formed(),
            frame.0 < core.frames_spec().metas_spec().len(),
            core.frames_spec().frame(frame).token is Some,
            core.frames_spec().meta(frame).active_local_reads == 0,
            core.frames_spec().meta(frame).active_fenced_leases == 0,
            !core.frames_spec().meta(frame).overflow(),
            core.citations().subset_of(allowed),
            timeline matches Some((tl, seq)) ==> (tl < core.timelines_spec().count_spec() && seq
                < core.timelines_spec().next_seq_spec()[tl as int]
                && core.timelines_spec().prefix_in(tl, seq, allowed)),
            ({
                let lw = core.frames_spec().meta(frame).last_write_ticket;
                core.timelines_spec().retired(lw) || (timeline matches Some((tl, seq)) && lw
                    != Ticket::NONE && lw.timeline_id() == tl && lw.sequence() <= seq)
            }),
            forall|j: int|
                0 <= j < 4 ==> {
                    let k = #[trigger] core.frames_spec().meta(frame).inline_read_tickets[j];
                    core.timelines_spec().retired(k) || (timeline matches Some((tl, seq)) && k
                        != Ticket::NONE && k.timeline_id() == tl && k.sequence() <= seq)
                },
        ensures
            slot_is_owned(
                core.frames_spec().frame(frame).token->Some_0,
                core.instance_id(),
                core.frames_spec().frame(frame).slot.loc,
            ),
            slot_frontier(core.frames_spec().frame(frame).token->Some_0)
                == core.frames_spec().frame(frame).frontier(),
            write_admitted(slot_frontier(core.frames_spec().frame(frame).token->Some_0), allowed),
            write_admitted(core.frames_spec().frame(frame).frontier(), allowed),
    {
        reveal(CacheCore::well_formed);
        let m = core.frames_spec().meta(frame);
        let g = core.frames_spec().frame(frame);
        let tl_tbl = core.timelines_spec();
        let led = core.ledger_spec()@;
        assert(core.frames_spec().valid_frame(frame, core.kernel_view()));
        assert(tl_tbl.well_formed(core.instance_id(), core.node(), &led));
        assert(m.valid_tickets(&tl_tbl));
        assert(m.ticket(4) == m.last_write_ticket);
        if let Some(w) = g.frontier().last_writer {
            if !core.citations().contains(w) {
                let lw = m.last_write_ticket;
                assert(lw != Ticket::NONE);
                assert(tl_tbl.valid_ticket(lw));
                assert(tl_tbl.issued(lw.timeline_id(), lw.sequence()));
                let s = if w == tl_tbl.events_spec()@[(lw.timeline_id(), lw.sequence())] {
                    lw.sequence()
                } else {
                    assert(tl_tbl.ticket_covers(lw, w));
                    choose|s: u64|
                        1 <= s <= lw.sequence() && #[trigger] tl_tbl.events_spec()@[(
                            lw.timeline_id(),
                            s,
                        )] == w
                };
                assert(1 <= s <= lw.sequence());
                assert(tl_tbl.issued(lw.timeline_id(), s));
                assert(tl_tbl.events_spec()@.contains_key((lw.timeline_id(), s)));
                assert(tl_tbl.events_spec()@[(lw.timeline_id(), s)] == w);
                if tl_tbl.retired(lw) {
                    assert(s <= tl_tbl.confirmed_seq_spec()[lw.timeline_id() as int]);
                    assert(tl_tbl.observed(lw.timeline_id(), s, core.node(), led.knows));
                    assert(led.submitted.dom().contains(w));
                    assert(led.knows.set().contains((core.node(), w)));
                    assert(core.citations().contains(w));
                } else {
                    let (tl, seq) = timeline.unwrap();
                    assert(lw.timeline_id() == tl && s <= seq);
                    assert(allowed.contains(w));
                }
            }
            assert(allowed.contains(w));
        }
        assert forall|r: TransferEvent| #[trigger]
            g.frontier().readers.contains(r) implies allowed.contains(r) by {
            if !core.citations().contains(r) {
                assert(m.accounts(core.frames_spec().ovf(frame), &tl_tbl, core.node(), &led, r));
                let (t, s) = choose|t: TimelineId, s: u64|
                    tl_tbl.issued(t, s) && #[trigger] tl_tbl.events_spec()@[(t, s)] == r
                        && m.bounds_reader(core.frames_spec().ovf(frame), t, s);
                let j = choose|j: int|
                    0 <= j < 4 && {
                        let k = #[trigger] m.inline_read_tickets[j];
                        k != Ticket::NONE && k.timeline_id() == t && s <= k.sequence()
                    };
                let k = m.inline_read_tickets[j];
                assert(m.ticket(j) == k);
                assert(tl_tbl.valid_ticket(k));
                assert(tl_tbl.events_spec()@.contains_key((t, s)));
                if tl_tbl.retired(k) {
                    assert(s <= tl_tbl.confirmed_seq_spec()[t as int]);
                    assert(tl_tbl.observed(t, s, core.node(), led.knows));
                    assert(led.submitted.dom().contains(r));
                    assert(led.knows.set().contains((core.node(), r)));
                    assert(core.citations().contains(r));
                } else {
                    let (tl, seq) = timeline.unwrap();
                    assert(k.timeline_id() == tl && s <= seq);
                    assert(allowed.contains(r));
                }
            }
            assert(allowed.contains(r));
        }
    }

    proof fn lemma_mut_host_post_park(
        before: &CacheCore,
        mid: &CacheCore,
        after: &CacheCore,
        fp: CoreFootprint,
        fp_post: CoreFootprint,
        frame: FrameId,
        hi: int,
        hosts: &Vec<HostBackend>,
        host_ctx: &SyncContext,
        devices: &Vec<D>,
        nvme: &super::nvme_storage::NvmeStorage,
        peers: &super::peer_storage::PeerStorage<T>,
    )
        requires
            before.well_formed(),
            mid.well_formed(),
            after.well_formed(),
            0 <= hi < hosts@.len(),
            frame.0 < before.frames_spec().metas_spec().len(),
            before.frames_spec().meta(frame).state == STATE_MUTABLE,
            !before.frames_spec().meta(frame).token_checked_out(),
            before.frames_spec().frame(frame).token is Some,
            fp.touched_in_flight_frames == ISet::empty().insert(frame),
            fp.touched_internal_leases == ISet::empty(),
            fp.touched_fenced_shares == ISet::empty(),
            fp.versions == VersionFootprint::fresh_local_only(),
            fp.allowed_sources matches Some(srcs) && srcs.contains(host_ctx.source@.source()),
            fp.allowed_sources == Some(ISet::empty().insert(host_ctx.source@.source())),
            fp.written_in_flight_frames == ISet::empty() || fp.written_in_flight_frames
                == ISet::empty().insert(frame),
            fp_post == (CoreFootprint {
                touched_in_flight_frames: ISet::empty().insert(frame),
                ..CoreFootprint::preserve_all(None, None)
            }),
            core_transition(mid, after, fp_post),
            core_transition(before, after, fp),
            after.frames_spec().same_directory(&before.frames_spec()),
            after.version_registry_spec() == before.version_registry_spec(),
            after.spec_spec() == before.spec_spec(),
            before.has_version_registry() ==> before.all_versions_bound(),
            super::hosts_well_formed(hosts@, host_ctx, before),
            hosts@[hi].well_formed(mid),
            host_ctx.ready(mid.instance_id(), mid.node()),
            source_fresh_for_ledger(host_ctx.source@, mid.ledger_spec()@),
            host_ctx.source@.source().is_host(),
            forall|h: int|
                0 <= h < hosts@.len() && h != hi ==> !fp.touched_timelines.contains(
                    (#[trigger] hosts@[h]).timeline_spec(),
                ),
            forall|d: int|
                0 <= d < devices@.len() ==> {
                    &&& (#[trigger] devices@[d]).well_formed(before)
                    &&& !devices@[d].event_source_spec().is_host()
                    &&& !fp.touched_timelines.contains(devices@[d].timeline_id_spec())
                },
            super::nvme_storage::nvme_compatible(nvme, before, hosts@, devices@),
            forall|n: int|
                0 <= n < nvme@.len() ==> !fp.touched_timelines.contains(
                    (#[trigger] nvme@[n]).timeline_spec(),
                ),
            super::peer_storage::peer_storage_well_formed(peers, before, hosts@, devices@, nvme),
            #[cfg(feature = "rdma")]
            forall|p: int|
                0 <= p < peers@.len() ==> !fp.touched_timelines.contains(
                    (#[trigger] peers@[p]).rdma.timeline_id,
                ),
        ensures
            after.frames_spec().tier_frame_sizes_spec()
                == before.frames_spec().tier_frame_sizes_spec(),
            host_ctx.ready(after.instance_id(), after.node()),
            source_fresh_for_ledger(host_ctx.source@, after.ledger_spec()@),
            super::hosts_well_formed(hosts@, host_ctx, after),
            forall|d: int| 0 <= d < devices@.len() ==> (#[trigger] devices@[d]).well_formed(after),
            super::nvme_storage::nvme_compatible(nvme, after, hosts@, devices@),
            super::peer_storage::peer_storage_well_formed(peers, after, hosts@, devices@, nvme),
            after.has_version_registry() ==> after.all_versions_bound(),
    {
        lemma_core_wf_facts(before);
        lemma_core_wf_facts(after);
        assert(after.instance_id() == before.instance_id() && after.node() == before.node()
            && after.frames_spec().tier_frame_sizes_spec()
            == before.frames_spec().tier_frame_sizes_spec()) by {
            reveal(core_transition);
            reveal(FrameTable::same_layout);
        }
        lemma_core_transition_preserves_source(mid, after, fp_post, host_ctx.source@);
        assert forall|h: int| 0 <= h < hosts@.len() implies (#[trigger] hosts@[h]).well_formed(
            after,
        ) by {
            if h == hi {
                lemma_core_transition_preserves_host(mid, after, fp_post, &hosts@[h]);
            } else {
                lemma_core_transition_preserves_host(before, after, fp, &hosts@[h]);
            }
        }
        assert forall|d: int| 0 <= d < devices@.len() implies device_puts_untouched(
            (#[trigger] devices@[d]).pending_puts_spec(),
            before,
            fp,
        ) by {
            let c = devices@[d];
            c.lemma_pending_put_model();
            let puts = c.pending_puts_spec();
            assert forall|i: int| 0 <= i < puts.len() implies (#[trigger] puts[i]).frame
                != frame by {
                c.lemma_pending_put_valid(before, i);
            }
        }
        assert forall|d: int| 0 <= d < devices@.len() implies (#[trigger] devices@[d]).well_formed(
            after,
        ) by {
            devices@[d].preserve_across_core_transition(before, after, fp);
        }
        #[cfg(feature = "nvme")]
        {
            assert forall|n: int| 0 <= n < nvme@.len() implies (
            #[trigger] nvme@[n]).pending_untouched(before, fp) by {
                let pending = nvme@[n].pending_transfers_spec();
                assert forall|k: int| 0 <= k < pending.len() implies ((
                #[trigger] pending[k]) matches Some(op) ==> !fp.touched_in_flight_frames.contains(
                    op.hop.dst_frame,
                )) by {
                    if pending[k].is_some() {
                        lemma_nvme_op_valid_facts(&nvme@[n], before, k);
                    }
                }
            }
        }
        lemma_preserve_nvme(before, after, fp, nvme);
        lemma_peer_pulls_untouched_not_checked_out_sealing(peers, before, fp);
        lemma_preserve_peer_storage(before, after, fp, peers);
        if after.has_version_registry() {
            assert(after.all_versions_bound()) by {
                reveal(FrameTable::same_directory);
            }
        }
    }

    /// Synchronously write `data` into an anonymous `STATE_MUTABLE` Host-DRAM frame.
    /// Returns `Err(CoreError::WouldConflict)` if any local read or unretired access
    /// ticket is still live on `frame`.
    pub fn write_mut_host(
        &mut self,
        Tracked(instance): Tracked<&TransferInstance>,
        frame: FrameId,
        data: &[u8],
    ) -> (r: BackendResult<()>)
        requires
            old(self).well_formed(),
            instance.id() == old(self).core_spec().instance_id(),
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).peers_spec() == old(self).peers_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            final(self).core_spec().spec_spec() == old(self).core_spec().spec_spec(),
    {
        hide(CacheCore::well_formed);
        hide(replica_valid);
        hide(complete_receipts);
        let Some(hi) = self.host_index_for_frame(frame) else {
            return Err(CoreError::UnsupportedTier);
        };
        proof {
            lemma_core_wf_facts(&self.core);
            lemma_slab_frame_slot(
                &self.core,
                self.hosts@[hi as int].tier,
                self.hosts@[hi as int].first_frame,
                self.hosts@[hi as int].num_frames,
                self.hosts@[hi as int].buffer.space(),
                frame,
            );
        }
        let host_tier = self.hosts[hi].tier;
        let host_tl = self.hosts[hi].timeline;
        if data.len() != self.core.registered_tier_frame_size(host_tier) {
            return Err(CoreError::InvalidArgument);
        }
        let Some(meta) = self.core.frame_meta(frame) else {
            return Err(CoreError::InvalidArgument);
        };
        if meta.state != STATE_MUTABLE || (meta.flags & FLAG_READ_OVERFLOW) != 0
            || !self.core.timelines().is_retired(meta.last_write_ticket)
            || !self.core.timelines().is_retired(meta.inline_read_tickets[0])
            || !self.core.timelines().is_retired(meta.inline_read_tickets[1])
            || !self.core.timelines().is_retired(meta.inline_read_tickets[2])
            || !self.core.timelines().is_retired(meta.inline_read_tickets[3]) {
            return Err(CoreError::WouldConflict);
        }
        if self.core.timelines().next_sequences()[host_tl as usize] > MAX_TICKET_SEQ {
            return Err(CoreError::SequenceExhausted);
        }
        let ghost before = self.core;
        let ghost slot = self.core.frames_spec().frame(frame).slot;
        let ghost src = self.host_ctx.source@.source();
        let Tracked(mut tok) = self.core.checkout_in_flight_token(frame)?;
        let ghost after_checkout = self.core;
        proof {
            assert(before.frames_spec().meta(frame).active_fenced_leases == 0) by {
                reveal(CacheCore::well_formed);
                assert(before.frames_spec().valid_frame(frame, before.kernel_view()));
            }
            Self::lemma_parked_frame_write_admitted(&before, frame, before.citations(), None);
            assert(Some(tok) == before.frames_spec().frame(frame).token);
            assert(tok == before.frames_spec().frame(frame).token->Some_0);
            assert(after_checkout.citations() == before.citations());
            let fp_co = CoreFootprint {
                touched_in_flight_frames: ISet::empty().insert(frame),
                ..CoreFootprint::preserve_all(None, None)
            };
            assert(core_transition(&before, &after_checkout, fp_co)) by {
                reveal(core_transition);
                reveal(FrameTable::same_layout);
                reveal(FrameTable::same_directory);
                reveal(FrameTable::preserves_in_flight);
            }
            lemma_core_transition_preserves_host(
                &before,
                &after_checkout,
                fp_co,
                &self.hosts@[hi as int],
            );
        }
        let (ticket, cert) = self.hosts[hi].write_and_certify_host_slot_with(
            &mut self.host_ctx,
            &mut self.core,
            Tracked(instance),
            frame,
            Ghost(slot),
            Tracked(&mut tok),
            Some(data),
        );
        let ghost after_write = self.core;
        self.core.park_in_flight_write(frame, Tracked(tok), ticket);
        proof {
            lemma_core_wf_facts(&before);
            lemma_core_wf_facts(&after_write);
            lemma_core_wf_facts(&self.core);
            lemma_core_frames_separated(&before);
            let fp = CoreFootprint {
                touched_in_flight_frames: ISet::empty().insert(frame),
                written_in_flight_frames: ISet::empty().insert(frame),
                ..CoreFootprint::preserve_all(Some(host_tl), Some(src))
            };
            let fp_post = CoreFootprint {
                touched_in_flight_frames: ISet::empty().insert(frame),
                ..CoreFootprint::preserve_all(None, None)
            };
            assert(core_transition(&after_write, &self.core, fp_post)) by {
                reveal(core_transition);
                reveal(FrameTable::same_layout);
                reveal(FrameTable::same_directory);
                reveal(FrameTable::preserves_in_flight);
            }
            assert(core_transition(&before, &self.core, fp)) by {
                reveal(core_transition);
                reveal(FrameTable::same_layout);
                reveal(FrameTable::same_directory);
                reveal(FrameTable::preserves_in_flight);
                assert(self.core.frames_spec().same_layout(&before.frames_spec()));
                assert(self.core.frames_spec().preserves_fenced_leases(&before.frames_spec()));
                assert(self.core.frames_spec().preserves_in_flight(
                    &before.frames_spec(),
                    Some(frame),
                ));
                assert(self.core.timelines_spec() == after_write.timelines_spec());
                assert(self.core.ledger_spec() == after_write.ledger_spec());
                assert(self.core.active_leases_spec() == before.active_leases_spec());
                assert forall|t: TimelineId|
                    t < before.timelines_spec().count_spec() && !fp.touched_timelines.contains(
                        t,
                    ) implies {
                    &&& (#[trigger] self.core.timelines_spec().next_seq_spec()[t as int])
                        == before.timelines_spec().next_seq_spec()[t as int]
                    &&& self.core.timelines_spec().confirmed_seq_spec()[t as int]
                        == before.timelines_spec().confirmed_seq_spec()[t as int]
                } by {
                    assert(t != host_tl);
                    assert(after_write.timelines_spec().next_seq_spec()[t as int]
                        == before.timelines_spec().next_seq_spec()[t as int]);
                }
                assert forall|t: TimelineId, s: u64|
                    t < before.timelines_spec().count_spec() && !fp.touched_timelines.contains(t)
                        && 1 <= s
                        < before.timelines_spec().next_seq_spec()[t as int] implies #[trigger] self.core.timelines_spec().events_spec()@[(
                t, s)] == before.timelines_spec().events_spec()@[(t, s)] by {
                    assert(t != host_tl);
                    assert(after_write.timelines_spec().next_seq_spec()[t as int]
                        == before.timelines_spec().next_seq_spec()[t as int]);
                    assert(after_write.timelines_spec().events_spec()@[(t, s)]
                        == before.timelines_spec().events_spec()@[(t, s)]);
                }
                assert forall|e: TransferEvent| #[trigger]
                    self.core.ledger_spec()@.submitted.dom().contains(e)
                        && !before.ledger_spec()@.submitted.dom().contains(e) implies e.source
                    == src && forall|f: FrameId|
                    f != frame && f.0 < before.frames_spec().metas_spec().len()
                        && FrameTable::is_in_flight_state(
                        (#[trigger] before.frames_spec().meta(f)).state,
                    ) ==> !self.core.ledger_spec()@.submitted.map()[e].access.writes.contains(
                        before.frames_spec().frame(f).slot.loc,
                    ) by {
                    assert(e == cert@.writer);
                    assert forall|f: FrameId|
                        f != frame && f.0 < before.frames_spec().metas_spec().len()
                            && FrameTable::is_in_flight_state(
                            (#[trigger] before.frames_spec().meta(f)).state,
                        ) implies !self.core.ledger_spec()@.submitted.map()[cert@.writer].access.writes.contains(
                    before.frames_spec().frame(f).slot.loc) by {
                        if f.0 < frame.0 {
                            assert(before.frames_spec().frame(f).slot.loc
                                != before.frames_spec().frame(frame).slot.loc);
                        } else {
                            assert(before.frames_spec().frame(frame).slot.loc
                                != before.frames_spec().frame(f).slot.loc);
                        }
                    }
                }
            }
            Self::lemma_mut_host_post_park(
                &before,
                &after_write,
                &self.core,
                fp,
                fp_post,
                frame,
                hi as int,
                &self.hosts,
                &self.host_ctx,
                &self.devices,
                &self.nvme,
                &self.peers,
            );
        }
        Ok(())
    }

    /// Synchronously read an anonymous `STATE_MUTABLE` Host-DRAM frame into `dst`.
    /// Returns `Err(CoreError::WouldConflict)` if any local read or unretired write
    /// ticket is still live on `frame`.
    pub fn read_mut_host(
        &mut self,
        Tracked(instance): Tracked<&TransferInstance>,
        frame: FrameId,
        dst: &mut [u8],
    ) -> (r: BackendResult<()>)
        requires
            old(self).well_formed(),
            instance.id() == old(self).core_spec().instance_id(),
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).peers_spec() == old(self).peers_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            final(self).core_spec().spec_spec() == old(self).core_spec().spec_spec(),
            final(dst)@.len() == old(dst)@.len(),
    {
        hide(CacheCore::well_formed);
        hide(replica_valid);
        hide(complete_receipts);
        let Some(hi) = self.host_index_for_frame(frame) else {
            return Err(CoreError::UnsupportedTier);
        };
        proof {
            lemma_core_wf_facts(&self.core);
            lemma_slab_frame_slot(
                &self.core,
                self.hosts@[hi as int].tier,
                self.hosts@[hi as int].first_frame,
                self.hosts@[hi as int].num_frames,
                self.hosts@[hi as int].buffer.space(),
                frame,
            );
        }
        let host_tier = self.hosts[hi].tier;
        if dst.len() != self.core.registered_tier_frame_size(host_tier) {
            return Err(CoreError::InvalidArgument);
        }
        let Some(meta) = self.core.frame_meta(frame) else {
            return Err(CoreError::InvalidArgument);
        };
        if meta.state != STATE_MUTABLE || !self.core.timelines().is_retired(
            meta.last_write_ticket,
        ) {
            return Err(CoreError::WouldConflict);
        }
        let old_lw = meta.last_write_ticket;
        let ghost before = self.core;
        let ghost slot = self.core.frames_spec().frame(frame).slot;
        let ghost src = self.host_ctx.source@.source();
        let Tracked(tok) = self.core.checkout_in_flight_token(frame)?;
        let ghost after_checkout = self.core;
        proof {
            assert(before.frames_spec().meta(frame).active_fenced_leases == 0) by {
                reveal(CacheCore::well_formed);
                assert(before.frames_spec().valid_frame(frame, before.kernel_view()));
            }
            Self::lemma_parked_frame_read_admitted(&before, frame);
            assert(Some(tok) == before.frames_spec().frame(frame).token);
            assert(tok == before.frames_spec().frame(frame).token->Some_0);
            assert(after_checkout.citations() == before.citations());
            let fp_co = CoreFootprint {
                touched_in_flight_frames: ISet::empty().insert(frame),
                ..CoreFootprint::preserve_all(None, None)
            };
            assert(core_transition(&before, &after_checkout, fp_co)) by {
                reveal(core_transition);
                reveal(FrameTable::same_layout);
                reveal(FrameTable::same_directory);
                reveal(FrameTable::preserves_in_flight);
            }
            lemma_core_transition_preserves_host(
                &before,
                &after_checkout,
                fp_co,
                &self.hosts@[hi as int],
            );
        }
        let Tracked(tok) = self.hosts[hi].read_mut_host_slot_with(
            &mut self.host_ctx,
            &mut self.core,
            Tracked(instance),
            frame,
            Ghost(slot),
            Tracked(tok),
            dst,
        );
        let ghost after_read = self.core;
        proof {
            assert(after_read.timelines_spec().valid_ticket(old_lw)) by {
                reveal(CacheCore::well_formed);
            }
            assert(before.citations().subset_of(after_read.citations())) by {
                reveal(core_transition);
            }
            assert forall|ev: TransferEvent| #[trigger]
                slot_frontier(tok).readers.contains(ev) implies after_read.frames_spec().meta(
                frame,
            ).accounts(
                after_read.frames_spec().ovf(frame),
                &after_read.timelines_spec(),
                after_read.node(),
                &after_read.ledger_spec()@,
                ev,
            ) by {
                if !after_read.citations().contains(ev) {
                    assert(before.frames_spec().frame(frame).frontier().readers.contains(ev));
                    assert(before.frames_spec().meta(frame).accounts(
                        before.frames_spec().ovf(frame),
                        &before.timelines_spec(),
                        before.node(),
                        &before.ledger_spec()@,
                        ev,
                    )) by {
                        reveal(CacheCore::well_formed);
                    }
                    assert(after_read.timelines_spec() == before.timelines_spec());
                    assert(after_read.frames_spec().ovf(frame) == before.frames_spec().ovf(frame));
                    assert(after_read.frames_spec().meta(frame).overflow()
                        == before.frames_spec().meta(frame).overflow());
                    assert(after_read.frames_spec().meta(frame).inline_read_tickets
                        == before.frames_spec().meta(frame).inline_read_tickets);
                }
            }
        }
        self.core.park_in_flight_write(frame, Tracked(tok), old_lw);
        proof {
            lemma_core_wf_facts(&before);
            lemma_core_wf_facts(&after_read);
            lemma_core_wf_facts(&self.core);
            let fp = CoreFootprint {
                touched_in_flight_frames: ISet::empty().insert(frame),
                ..CoreFootprint::preserve_all(None, Some(src))
            };
            let fp_post = CoreFootprint {
                touched_in_flight_frames: ISet::empty().insert(frame),
                ..CoreFootprint::preserve_all(None, None)
            };
            assert(core_transition(&after_read, &self.core, fp_post)) by {
                reveal(core_transition);
                reveal(FrameTable::same_layout);
                reveal(FrameTable::same_directory);
                reveal(FrameTable::preserves_in_flight);
            }
            assert(core_transition(&before, &self.core, fp)) by {
                reveal(core_transition);
                reveal(FrameTable::same_layout);
                reveal(FrameTable::same_directory);
                reveal(FrameTable::preserves_in_flight);
                assert(self.core.frames_spec().same_layout(&before.frames_spec()));
                assert(self.core.frames_spec().preserves_fenced_leases(&before.frames_spec()));
                assert(self.core.frames_spec().preserves_in_flight(
                    &before.frames_spec(),
                    Some(frame),
                ));
                assert(self.core.timelines_spec() == after_read.timelines_spec());
                assert(self.core.ledger_spec() == after_read.ledger_spec());
                assert(self.core.active_leases_spec() == before.active_leases_spec());
            }
            Self::lemma_mut_host_post_park(
                &before,
                &after_read,
                &self.core,
                fp,
                fp_post,
                frame,
                hi as int,
                &self.hosts,
                &self.host_ctx,
                &self.devices,
                &self.nvme,
                &self.peers,
            );
        }
        Ok(())
    }

    /// Return a transient parked `STATE_SEALING` frame (`bound_key == None`) back to `STATE_MUTABLE`.
    pub fn unseal_transient_to_mut(&mut self, frame: FrameId) -> (r: BackendResult<()>)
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
    {
        hide(CacheCore::well_formed);
        let Some(meta) = self.core.frame_meta(frame) else {
            return Err(CoreError::InvalidArgument);
        };
        let lw_ticket = meta.last_write_ticket;
        if !lw_ticket.is_none() {
            let mut di: usize = 0;
            while di < self.devices.len()
                invariant
                    di <= self.devices@.len(),
                    forall|k: int|
                        0 <= k < di ==> (#[trigger] self.devices@[k]).timeline_id_spec()
                            != lw_ticket.timeline_id(),
                decreases self.devices@.len() - di,
            {
                if self.devices[di].timeline_id() == lw_ticket.timeline() {
                    return Err(CoreError::WouldConflict);
                }
                di += 1;
            }
        }
        let ghost before = self.core;
        self.core.unseal_transient_to_mut(frame)?;
        proof {
            lemma_core_wf_facts(&before);
            lemma_core_wf_facts(&self.core);
            let fp = CoreFootprint {
                touched_in_flight_frames: ISet::empty().insert(frame),
                ..CoreFootprint::preserve_all(None, None)
            };
            assert(core_transition(&before, &self.core, fp)) by {
                reveal(core_transition);
                reveal(FrameTable::same_layout);
                reveal(FrameTable::same_directory);
                reveal(FrameTable::preserves_in_flight);
            }
            assert forall|d: int| 0 <= d < self.devices@.len() implies device_puts_untouched(
                (#[trigger] self.devices@[d]).pending_puts_spec(),
                &before,
                fp,
            ) by {
                let c = self.devices@[d];
                c.lemma_pending_put_model();
                let puts = c.pending_puts_spec();
                assert forall|i: int| 0 <= i < puts.len() implies (#[trigger] puts[i]).frame
                    != frame by {
                    c.lemma_pending_put_valid(&before, i);
                }
            }
            #[cfg(feature = "nvme")]
            {
                assert forall|n: int| 0 <= n < self.nvme@.len() implies (
                #[trigger] self.nvme@[n]).pending_untouched(&before, fp) by {
                    let pending = self.nvme@[n].pending_transfers_spec();
                    assert forall|k: int| 0 <= k < pending.len() implies ((
                    #[trigger] pending[k]) matches Some(op)
                        ==> !fp.touched_in_flight_frames.contains(op.hop.dst_frame)) by {
                        if pending[k].is_some() {
                            lemma_nvme_op_valid_facts(&self.nvme@[n], &before, k);
                        }
                    }
                }
            }
            lemma_peer_pulls_untouched_not_checked_out_sealing(&self.peers, &before, fp);
            Self::lemma_preserve_siblings(
                &before,
                &self.core,
                fp,
                &self.hosts,
                &self.host_ctx,
                &self.devices,
                &self.nvme,
                &self.peers,
            );
            if self.core.has_version_registry() {
                assert(self.core.all_versions_bound()) by {
                    reveal(FrameTable::same_directory);
                }
            }
        }
        Ok(())
    }

    /// Pin any `STATE_PUBLISHED` frame (Host, GPU, or NVMe) by `FrameId`.
    pub fn pin_published_by_frame(
        &mut self,
        Tracked(instance): Tracked<&TransferInstance>,
        Tracked(shares): Tracked<&mut ShareSource>,
        frame: FrameId,
    ) -> (r: BackendResult<Option<(ReadLeaseHandle, VersionId, Tracked<ShareCap>)>>)
        requires
            old(self).well_formed(),
            instance.id() == old(self).core_spec().instance_id(),
            old(shares).well_formed(),
            old(shares).id() == old(self).core_spec().instance_id(),
            old(shares).node() == old(self).core_spec().node(),
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).peers_spec() == old(self).peers_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            final(self).core_spec().spec_spec() == old(self).core_spec().spec_spec(),
            final(shares).well_formed(),
            final(shares).id() == old(shares).id(),
            final(shares).node() == old(shares).node(),
    {
        hide(CacheCore::well_formed);
        if self.core.check_published_frame(frame).is_err() {
            return Ok(None);
        }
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
            if self.core.has_version_registry() {
                assert(self.core.all_versions_bound()) by {
                    reveal(FrameTable::same_directory);
                }
            }
        }
        Ok(Some((handle, version, cap)))
    }

    /// Pin a parked `STATE_MUTABLE` frame for an exclusive-source read (`FetchSource::LocalMut`).
    pub fn pin_mut_by_frame(
        &mut self,
        Tracked(instance): Tracked<&TransferInstance>,
        Tracked(shares): Tracked<&mut ShareSource>,
        frame: FrameId,
    ) -> (r: BackendResult<Option<(ReadLeaseHandle, Tracked<ShareCap>)>>)
        requires
            old(self).well_formed(),
            instance.id() == old(self).core_spec().instance_id(),
            old(shares).well_formed(),
            old(shares).id() == old(self).core_spec().instance_id(),
            old(shares).node() == old(self).core_spec().node(),
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).peers_spec() == old(self).peers_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            final(self).core_spec().spec_spec() == old(self).core_spec().spec_spec(),
            final(shares).well_formed(),
            final(shares).id() == old(shares).id(),
            final(shares).node() == old(shares).node(),
    {
        hide(CacheCore::well_formed);
        let Some(meta) = self.core.frame_meta(frame) else {
            return Err(CoreError::InvalidArgument);
        };
        if meta.state != STATE_MUTABLE {
            return Ok(None);
        }
        let ghost before = self.core;
        let (handle, cap) = match self.core.acquire_mut_read_lease(
            frame,
            false,
            Tracked(instance),
            Tracked(shares),
        ) {
            Ok(pair) => pair,
            Err(CoreError::WouldConflict) => return Ok(None),
            Err(e) => return Err(e),
        };
        proof {
            lemma_core_wf_facts(&before);
            lemma_core_wf_facts(&self.core);
            assert(before.frames_spec().frame(frame).token is Some) by {
                reveal(CacheCore::well_formed);
            }
            let fp = CoreFootprint {
                touched_in_flight_frames: ISet::empty().insert(frame),
                ..CoreFootprint::preserve_all(None, None)
            };
            assert(core_transition(&before, &self.core, fp)) by {
                reveal(core_transition);
                reveal(FrameTable::same_directory);
                reveal(FrameTable::preserves_in_flight);
            }
            Self::lemma_preserve_siblings_after_read_pin(
                &before,
                &self.core,
                frame,
                &self.hosts,
                &self.host_ctx,
                &self.devices,
                &self.nvme,
                &self.peers,
            );
        }
        Ok(Some((handle, cap)))
    }

    proof fn lemma_copy_into_mut_preserve_siblings(
        before: &CacheCore,
        after: &CacheCore,
        src_frame: FrameId,
        dst_frame: FrameId,
        dst_timeline: TimelineId,
        dst_src_ev: EventSource,
        di: int,
        hosts: &Vec<HostBackend>,
        host_ctx: &SyncContext,
        devices: &Vec<D>,
        nvme: &super::nvme_storage::NvmeStorage,
        peers: &super::peer_storage::PeerStorage<T>,
    )
        requires
            before.well_formed(),
            after.well_formed(),
            0 <= di < devices@.len(),
            src_frame.0 < before.frames_spec().metas_spec().len(),
            dst_frame.0 < before.frames_spec().metas_spec().len(),
            before.frames_spec().meta(dst_frame).state == STATE_MUTABLE,
            !before.frames_spec().meta(dst_frame).token_checked_out(),
            before.frames_spec().frame(dst_frame).token is Some,
            before.frames_spec().meta(src_frame).state == STATE_PUBLISHED
                || before.frames_spec().meta(src_frame).state == STATE_MUTABLE || (
            before.frames_spec().meta(src_frame).state == STATE_SEALING
                && !before.frames_spec().meta(src_frame).token_checked_out()
                && before.frames_spec().frame(src_frame).token is Some && (forall|d: int|
                0 <= d < devices@.len() ==> before.frames_spec().meta(src_frame).last_write_ticket
                    == Ticket::NONE || before.frames_spec().meta(
                    src_frame,
                ).last_write_ticket.timeline_id() != (#[trigger] devices@[d]).timeline_id_spec())),
            !dst_src_ev.is_host(),
            core_transition(
                before,
                after,
                CoreFootprint {
                    touched_in_flight_frames: ISet::empty().insert(dst_frame).insert(src_frame),
                    written_in_flight_frames: ISet::empty().insert(dst_frame),
                    ..CoreFootprint::preserve_all(Some(dst_timeline), Some(dst_src_ev))
                },
            ),
            after.frames_spec().versions_spec()@ == before.frames_spec().versions_spec()@,
            after.version_registry_spec() == before.version_registry_spec(),
            after.spec_spec() == before.spec_spec(),
            before.has_version_registry() ==> before.all_versions_bound(),
            super::hosts_well_formed(hosts@, host_ctx, before),
            host_ctx.ready(before.instance_id(), before.node()),
            source_fresh_for_ledger(host_ctx.source@, before.ledger_spec()@),
            host_ctx.source@.source().is_host(),
            forall|h: int|
                0 <= h < hosts@.len() ==> dst_timeline != (#[trigger] hosts@[h]).timeline_spec(),
            forall|d: int|
                0 <= d < devices@.len() ==> {
                    &&& (#[trigger] devices@[d]).well_formed(before)
                    &&& dst_timeline != devices@[d].timeline_id_spec()
                    &&& dst_src_ev != devices@[d].event_source_spec()
                },
            devices@[di].well_formed(after),
            super::nvme_storage::nvme_compatible(nvme, before, hosts@, devices@),
            nvme_timeline_distinct(nvme, dst_timeline),
            super::peer_storage::peer_storage_well_formed(peers, before, hosts@, devices@, nvme),
            peer_storage_timeline_distinct(peers, dst_timeline),
        ensures
            after.frames_spec().tier_frame_sizes_spec()
                == before.frames_spec().tier_frame_sizes_spec(),
            host_ctx.ready(after.instance_id(), after.node()),
            source_fresh_for_ledger(host_ctx.source@, after.ledger_spec()@),
            super::hosts_well_formed(hosts@, host_ctx, after),
            forall|d: int| 0 <= d < devices@.len() ==> (#[trigger] devices@[d]).well_formed(after),
            super::nvme_storage::nvme_compatible(nvme, after, hosts@, devices@),
            super::peer_storage::peer_storage_well_formed(peers, after, hosts@, devices@, nvme),
            after.has_version_registry() ==> after.all_versions_bound(),
    {
        hide(CacheCore::well_formed);
        hide(replica_valid);
        hide(complete_receipts);
        let fp = CoreFootprint {
            touched_in_flight_frames: ISet::empty().insert(dst_frame).insert(src_frame),
            written_in_flight_frames: ISet::empty().insert(dst_frame),
            ..CoreFootprint::preserve_all(Some(dst_timeline), Some(dst_src_ev))
        };
        lemma_core_wf_facts(before);
        lemma_core_wf_facts(after);
        assert(after.instance_id() == before.instance_id() && after.node() == before.node()
            && after.frames_spec().tier_frame_sizes_spec()
            == before.frames_spec().tier_frame_sizes_spec()) by {
            reveal(core_transition);
            reveal(FrameTable::same_layout);
        }
        lemma_core_transition_preserves_source(before, after, fp, host_ctx.source@);
        assert forall|h: int| 0 <= h < hosts@.len() implies (#[trigger] hosts@[h]).well_formed(
            after,
        ) by {
            lemma_core_transition_preserves_host(before, after, fp, &hosts@[h]);
        }
        assert forall|d: int| 0 <= d < devices@.len() implies (#[trigger] devices@[d]).well_formed(
            after,
        ) by {
            if d != di {
                let c = devices@[d];
                c.lemma_pending_put_model();
                let puts = c.pending_puts_spec();
                assert(device_puts_untouched(puts, before, fp)) by {
                    assert forall|i: int| 0 <= i < puts.len() implies (#[trigger] puts[i]).frame
                        != dst_frame && puts[i].frame != src_frame by {
                        c.lemma_pending_put_valid(before, i);
                    }
                }
                c.preserve_across_core_transition(before, after, fp);
            }
        }
        #[cfg(feature = "nvme")]
        {
            assert forall|n: int| 0 <= n < nvme@.len() implies (
            #[trigger] nvme@[n]).pending_untouched(before, fp) by {
                let pending = nvme@[n].pending_transfers_spec();
                assert forall|k: int| 0 <= k < pending.len() implies ((
                #[trigger] pending[k]) matches Some(op) ==> !fp.touched_in_flight_frames.contains(
                    op.hop.dst_frame,
                )) by {
                    if pending[k].is_some() {
                        lemma_nvme_op_valid_facts(&nvme@[n], before, k);
                    }
                }
            }
        }
        lemma_preserve_nvme(before, after, fp, nvme);
        lemma_peer_pulls_untouched_not_checked_out_sealing(peers, before, fp);
        lemma_preserve_peer_storage(before, after, fp, peers);
        if after.has_version_registry() {
            assert(after.all_versions_bound()) by {
                reveal(core_transition);
                reveal(FrameTable::same_directory);
            }
        }
    }

    fn copy_into_mut_device_checked(
        &mut self,
        Tracked(instance): Tracked<&TransferInstance>,
        Tracked(shares): Tracked<&mut ShareSource>,
        di: usize,
        src_frame: FrameId,
        dst_frame: FrameId,
        dst_stream: &mut D::Stream,
        dst_timeline: TimelineId,
    ) -> (r: BackendResult<(Ticket, Ghost<TransferEvent>)>)
        requires
            old(self).well_formed(),
            (di as int) < old(self).devices_spec().len(),
            src_frame.0 < old(self).core_spec().frames_spec().metas_spec().len(),
            dst_frame.0 < old(self).core_spec().frames_spec().metas_spec().len(),
            old(self).core_spec().frames_spec().meta(dst_frame).state == STATE_MUTABLE,
            !old(self).core_spec().frames_spec().meta(dst_frame).token_checked_out(),
            old(self).core_spec().frames_spec().meta(src_frame).state == STATE_PUBLISHED || old(
                self,
            ).core_spec().frames_spec().meta(src_frame).state == STATE_MUTABLE || (old(
                self,
            ).core_spec().frames_spec().meta(src_frame).state == STATE_SEALING && !old(
                self,
            ).core_spec().frames_spec().meta(src_frame).token_checked_out() && (forall|d: int|
                0 <= d < old(self).devices_spec().len() ==> old(
                    self,
                ).core_spec().frames_spec().meta(src_frame).last_write_ticket == Ticket::NONE
                    || old(self).core_spec().frames_spec().meta(
                    src_frame,
                ).last_write_ticket.timeline_id() != (#[trigger] old(
                    self,
                ).devices_spec()[d]).timeline_id_spec())),
            old(self).devices_spec()[di as int].caller_stream_valid(
                *old(dst_stream),
                &old(self).core_spec(),
                dst_timeline,
            ),
            forall|h: int|
                0 <= h < old(self).hosts_spec().len() ==> dst_timeline != (#[trigger] old(
                    self,
                ).hosts_spec()[h]).timeline_spec(),
            forall|d: int|
                0 <= d < old(self).devices_spec().len() ==> {
                    &&& dst_timeline != (#[trigger] old(self).devices_spec()[d]).timeline_id_spec()
                    &&& old(dst_stream).source().source() != old(
                        self,
                    ).devices_spec()[d].event_source_spec()
                },
            nvme_timeline_distinct(&old(self).nvme_spec(), dst_timeline),
            peer_storage_timeline_distinct(&old(self).peers_spec(), dst_timeline),
            instance.id() == old(self).core_spec().instance_id(),
            old(shares).well_formed(),
            old(shares).id() == old(self).core_spec().instance_id(),
            old(shares).node() == old(self).core_spec().node(),
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).peers_spec() == old(self).peers_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            final(self).core_spec().spec_spec() == old(self).core_spec().spec_spec(),
            final(shares).well_formed(),
            final(shares).id() == old(shares).id(),
            final(shares).node() == old(shares).node(),
            final(self).devices_spec()[di as int].caller_stream_valid(
                *final(dst_stream),
                &final(self).core_spec(),
                dst_timeline,
            ),
            final(dst_stream).source().source() == old(dst_stream).source().source(),
            r matches Ok((ticket, _)) ==> ticket != Ticket::NONE && ticket.timeline_id()
                == dst_timeline && final(self).core_spec().frames_spec().meta(dst_frame).state
                == STATE_SEALING && final(self).core_spec().frames_spec().frame(
                dst_frame,
            ).bound_key is None,
    {
        hide(CacheCore::well_formed);
        hide(replica_valid);
        hide(complete_receipts);
        let ghost before = self.core;
        let ghost dst_src_ev = dst_stream.source().source();
        proof {
            self.devices@[di as int].lemma_caller_stream_valid(*dst_stream, &before, dst_timeline);
            dst_stream.lemma_source_kind();
            assert(before.frames_spec().frame(dst_frame).token is Some) by {
                reveal(CacheCore::well_formed);
                assert(before.frames_spec().valid_frame(dst_frame, before.kernel_view()));
            }
            if before.frames_spec().meta(src_frame).state == STATE_SEALING {
                assert(before.frames_spec().frame(src_frame).token is Some) by {
                    reveal(CacheCore::well_formed);
                    assert(before.frames_spec().valid_frame(src_frame, before.kernel_view()));
                }
            }
        }
        let res = self.devices[di].copy_into_mut_device(
            &mut self.core,
            Tracked(instance),
            Tracked(shares),
            src_frame,
            dst_frame,
            dst_stream,
            dst_timeline,
        );
        proof {
            assert(self.hosts == old(self).hosts_spec());
            assert(self.devices == old(self).devices_spec());
            Self::lemma_copy_into_mut_preserve_siblings(
                &before,
                &self.core,
                src_frame,
                dst_frame,
                dst_timeline,
                dst_src_ev,
                di as int,
                &self.hosts,
                &self.host_ctx,
                &self.devices,
                &self.nvme,
                &self.peers,
            );
        }
        res
    }

    /// Asynchronously copy `src_frame` (`Published`, retired `Sealing`, or retired `Mutable`)
    /// into an idle `STATE_MUTABLE` `dst_frame` (`Dram <-> Gpu` or `Gpu -> Gpu`) on caller
    /// `dst_stream`, transitioning `dst_frame` into transient `STATE_SEALING` without touching
    /// `Catalog` or burning a `VersionId`.
    pub fn copy_into_mut_device(
        &mut self,
        Tracked(instance): Tracked<&TransferInstance>,
        Tracked(shares): Tracked<&mut ShareSource>,
        src_frame: FrameId,
        dst_frame: FrameId,
        dst_stream: &mut D::Stream,
        dst_timeline: TimelineId,
    ) -> (r: BackendResult<(Ticket, Ghost<TransferEvent>)>)
        requires
            old(self).well_formed(),
            old(dst_stream).well_formed(),
            old(dst_stream).source().id() == old(self).core_spec().instance_id(),
            old(dst_stream).source().node() == old(self).core_spec().node(),
            old(dst_stream).source_kind_valid(),
            source_fresh_for_ledger(old(dst_stream).source(), old(self).core_spec().ledger_spec()@),
            old(dst_stream).infos().map().submap_of(
                old(self).core_spec().ledger_spec()@.submitted.map(),
            ),
            old(dst_stream).tail().subset_of(old(dst_stream).infos().dom()),
            forall|h: int|
                0 <= h < old(self).hosts_spec().len() ==> dst_timeline != (#[trigger] old(
                    self,
                ).hosts_spec()[h]).timeline_spec(),
            forall|d: int|
                0 <= d < old(self).devices_spec().len() ==> {
                    &&& dst_timeline != (#[trigger] old(self).devices_spec()[d]).timeline_id_spec()
                    &&& old(dst_stream).source().source() != old(
                        self,
                    ).devices_spec()[d].event_source_spec()
                },
            nvme_timeline_distinct(&old(self).nvme_spec(), dst_timeline),
            peer_storage_timeline_distinct(&old(self).peers_spec(), dst_timeline),
            instance.id() == old(self).core_spec().instance_id(),
            old(shares).well_formed(),
            old(shares).id() == old(self).core_spec().instance_id(),
            old(shares).node() == old(self).core_spec().node(),
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).peers_spec() == old(self).peers_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            final(self).core_spec().spec_spec() == old(self).core_spec().spec_spec(),
            final(shares).well_formed(),
            final(shares).id() == old(shares).id(),
            final(shares).node() == old(shares).node(),
            final(dst_stream).well_formed(),
            final(dst_stream).source().id() == final(self).core_spec().instance_id(),
            final(dst_stream).source().node() == final(self).core_spec().node(),
            final(dst_stream).source_kind_valid(),
            source_fresh_for_ledger(
                final(dst_stream).source(),
                final(self).core_spec().ledger_spec()@,
            ),
            final(dst_stream).infos().map().submap_of(
                final(self).core_spec().ledger_spec()@.submitted.map(),
            ),
            final(dst_stream).tail().subset_of(final(dst_stream).infos().dom()),
            final(dst_stream).source().source() == old(dst_stream).source().source(),
            r matches Ok((ticket, _)) ==> ticket != Ticket::NONE && ticket.timeline_id()
                == dst_timeline && final(self).core_spec().frames_spec().meta(dst_frame).state
                == STATE_SEALING && final(self).core_spec().frames_spec().frame(
                dst_frame,
            ).bound_key is None,
    {
        hide(CacheCore::well_formed);
        hide(replica_valid);
        hide(complete_receipts);
        let di_opt = if let Some(d) = self.device_index_for_frame(dst_frame) {
            Some(d)
        } else {
            self.device_index_for_frame(src_frame)
        };
        let Some(di) = di_opt else {
            return Err(CoreError::UnsupportedTier);
        };
        if !D::is_caller_timeline(&self.core, dst_timeline, dst_stream) {
            return Err(CoreError::InvalidArgument);
        }
        let Some(dst_meta) = self.core.frame_meta(dst_frame) else {
            return Err(CoreError::InvalidArgument);
        };
        if dst_meta.state != STATE_MUTABLE || (dst_meta.flags & FLAG_TOKEN_CHECKED_OUT) != 0 {
            return Err(CoreError::WouldConflict);
        }
        let Some(src_meta) = self.core.frame_meta(src_frame) else {
            return Err(CoreError::InvalidArgument);
        };
        if src_meta.state == STATE_SEALING {
            if (src_meta.flags & FLAG_TOKEN_CHECKED_OUT) != 0 {
                return Err(CoreError::WouldConflict);
            }
            let lw = src_meta.last_write_ticket;
            if !lw.is_none() {
                let mut k: usize = 0;
                while k < self.devices.len()
                    invariant
                        k <= self.devices@.len(),
                        forall|j: int|
                            0 <= j < k ==> lw.timeline_id() != (
                            #[trigger] self.devices@[j]).timeline_id_spec(),
                    decreases self.devices@.len() - k,
                {
                    if self.devices[k].timeline_id() == lw.timeline() {
                        return Err(CoreError::WouldConflict);
                    }
                    k += 1;
                }
            }
        } else if src_meta.state != STATE_PUBLISHED && src_meta.state != STATE_MUTABLE {
            return Err(CoreError::WouldConflict);
        }
        proof {
            lemma_core_wf_facts(&self.core);
            self.devices@[di as int].lemma_caller_stream_valid(
                *dst_stream,
                &self.core,
                dst_timeline,
            );
        }
        let res = self.copy_into_mut_device_checked(
            Tracked(instance),
            Tracked(shares),
            di,
            src_frame,
            dst_frame,
            dst_stream,
            dst_timeline,
        );
        proof {
            self.devices@[di as int].lemma_caller_stream_valid(
                *dst_stream,
                &self.core,
                dst_timeline,
            );
            assert(dst_stream.source().source() == old(dst_stream).source().source()) by {
                reveal(core_transition);
            }
        }
        res
    }
}

} // verus!
