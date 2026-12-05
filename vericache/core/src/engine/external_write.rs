//! Formally verified external GPU write reservations, asynchronous parked
//! publication/abort on caller device streams, caller stream fence tickets,
//! and direct-by-frame local lease acquisition.
use super::boundary::{
    bind_caller_device_stream, can_bind_caller_device_stream, is_caller_device_timeline,
};
use super::{DistributedEngine, GpuLease, HostLease, HostWriteReservation};
#[cfg(verus_only)]
use crate::backends::device::device_puts_untouched;
use crate::backends::device::{DeviceBackend, DeviceEvent, DeviceSlice, DeviceStream};
#[cfg(verus_only)]
use crate::backends::host::lemma_core_transition_preserves_host;
#[cfg(verus_only)]
use crate::backends::rdma::lemma_core_transition_preserves_peer_session;
#[cfg(verus_only)]
use crate::backends::slab_bound_to_core;
use crate::backends::BackendResult;
#[cfg(verus_only)]
use crate::backends::{
    core_transition, fenced_shares_preserved, lemma_core_transition_after_external_completion,
    lemma_core_transition_external_event, lemma_core_transition_no_event,
    lemma_core_transition_preserves_source, lemma_core_wf_facts, lemma_slab_bound_same_layout,
    lemma_slab_frame_slot, lemma_slab_owns_tier_frame, optional_set, source_fresh_for_ledger,
    CoreFootprint,
};
use crate::frame::*;
use crate::kernel::*;
use crate::provenance::PendingPutProof;
#[cfg(verus_only)]
use crate::provenance::{
    complete_receipts, event_succeeded, replica_survives_disjoint_writes, replica_valid,
    revoked_submap,
};
use crate::spec::*;
use crate::timeline::TimelineKind;
#[cfg(verus_only)]
use foundation::tracked::{closure_from, knowledge_of, EventInfo, Frontier};
use transfer::context::*;
use transfer::domain::SlotRef;
#[cfg(verus_only)]
use transfer::domain::{splice_bytes, write_access, NodeId, TransferDomain, TransferEvent};
use transfer::transport::ByteTransport;
#[cfg(verus_only)]
use transfer_core::memory::RdmaRegisterableSlab;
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

/// Exclusive reservation for an external direct write (e.g., an inference kernel)
/// into an initializing GPU VRAM frame.
#[must_use = "park or abort the GPU reservation on its issuing engine"]
pub struct GpuWriteReservation {
    pub(crate) core_id: Option<u64>,
    pub(crate) handle: WriteHandle,
    pub(crate) token: Tracked<SlotToken>,
    #[cfg_attr(not(verus_only), allow(dead_code))]
    pub(crate) version_name: Tracked<VersionUnused>,
    pub(crate) device_addr: usize,
    pub(crate) frame_size: usize,
}

impl GpuWriteReservation {
    pub open(crate) spec fn handle_spec(&self) -> WriteHandle {
        self.handle
    }

    pub open(crate) spec fn device_addr_spec(&self) -> usize {
        self.device_addr
    }

    pub open(crate) spec fn frame_size_spec(&self) -> usize {
        self.frame_size
    }

    #[inline]
    pub fn frame(&self) -> (r: FrameId)
        ensures
            r == self.handle_spec().frame,
    {
        self.handle.frame
    }

    #[inline]
    pub fn version(&self) -> (r: VersionId)
        ensures
            r == self.handle_spec().version,
    {
        self.handle.version
    }

    #[inline]
    pub fn key(&self) -> (r: ObjectKey)
        ensures
            r == self.handle_spec().key,
    {
        self.handle.key
    }

    #[inline]
    pub fn device_addr(&self) -> (r: usize)
        ensures
            r == self.device_addr_spec(),
    {
        self.device_addr
    }

    #[inline]
    pub fn frame_size(&self) -> (r: usize)
        ensures
            r == self.frame_size_spec(),
    {
        self.frame_size
    }

    pub open(crate) spec fn issued_by<'a, T: ByteTransport, D: DeviceBackend<'a>>(
        &self,
        engine: &DistributedEngine<'a, T, D>,
    ) -> bool {
        self.core_id == engine.core.runtime_id()
    }

    pub open(crate) spec fn valid_for<'a, T: ByteTransport, D: DeviceBackend<'a>>(
        &self,
        engine: &DistributedEngine<'a, T, D>,
    ) -> bool {
        let c = engine.core;
        let f = self.handle.frame;
        let v = self.handle.version;
        &&& self.issued_by(engine)
        &&& engine.device.spec_ref() matches Some(dev) && dev.owns_device(f) && self.handle.tier
            == dev.device_tier_spec()
        &&& f.0 < c.frames_spec().metas_spec().len()
        &&& c.frames_spec().meta(f).state == STATE_INITIALIZING
        &&& !c.frames_spec().meta(f).queued()
        &&& c.frames_spec().frame(f).token is None
        &&& c.frames_spec().frame(f).slot == self.handle.slot@
        &&& c.frames_spec().frame(f).tier == self.handle.tier
        &&& c.frames_spec().frame(f).bound_key == Some(self.handle.key)
        &&& c.frames_spec().frame(f).bound_version == Some(v)
        &&& v.origin_node == c.node_id_spec() && v.seq < c.next_version_seq_spec()
        &&& self.version_name@.instance_id() == cluster_version_instance_id()
        &&& self.version_name@.element() == (v.origin_node as NodeId, v.seq)
        &&& slot_is_owned(self.token@, c.instance_id(), self.handle.slot@.loc)
        &&& write_admitted(slot_frontier(self.token@), c.citations())
        &&& self.frame_size == c.frames_spec().tier_frame_size(self.handle.tier)
    }
}

/// An asynchronous external GPU write parked in `CacheCore` (`STATE_INITIALIZING`)
/// awaiting observation of its recorded hardware `event`.
#[must_use = "poll until Published or Aborted to reclaim the frame and event"]
pub struct PendingExternalDeviceWrite<E: DeviceEvent> {
    pub(crate) core_id: Option<u64>,
    pub(crate) frame: FrameId,
    pub(crate) tier: TierId,
    pub(crate) key: ObjectKey,
    pub(crate) version: VersionId,
    #[cfg_attr(not(verus_only), allow(dead_code))]
    pub(crate) slot: Ghost<SlotRef>,
    pub(crate) timeline: TimelineId,
    pub(crate) ticket: Ticket,
    pub(crate) event: E,
    #[cfg_attr(not(verus_only), allow(dead_code))]
    pub(crate) put_proof: Ghost<PendingPutProof>,
    #[cfg_attr(not(verus_only), allow(dead_code))]
    pub(crate) version_name: Tracked<VersionUnused>,
    pub(crate) publish: bool,
}

impl<E: DeviceEvent> PendingExternalDeviceWrite<E> {
    pub open(crate) spec fn frame_spec(&self) -> FrameId {
        self.frame
    }

    pub open(crate) spec fn version_spec(&self) -> VersionId {
        self.version
    }

    pub open(crate) spec fn key_spec(&self) -> ObjectKey {
        self.key
    }

    pub open(crate) spec fn ticket_spec(&self) -> Ticket {
        self.ticket
    }

    pub open(crate) spec fn timeline_spec(&self) -> TimelineId {
        self.timeline
    }

    pub open(crate) spec fn publish_spec(&self) -> bool {
        self.publish
    }

    #[inline]
    pub fn frame(&self) -> (r: FrameId)
        ensures
            r == self.frame_spec(),
    {
        self.frame
    }

    #[inline]
    pub fn version(&self) -> (r: VersionId)
        ensures
            r == self.version_spec(),
    {
        self.version
    }

    #[inline]
    pub fn key(&self) -> (r: ObjectKey)
        ensures
            r == self.key_spec(),
    {
        self.key
    }

    #[inline]
    pub fn ticket(&self) -> (r: Ticket)
        ensures
            r == self.ticket_spec(),
    {
        self.ticket
    }

    #[inline]
    pub fn timeline(&self) -> (r: TimelineId)
        ensures
            r == self.timeline_spec(),
    {
        self.timeline
    }

    #[inline]
    pub fn event_raw_handle(&self) -> usize {
        self.event.raw_handle()
    }

    #[inline]
    pub fn will_publish(&self) -> (r: bool)
        ensures
            r == self.publish_spec(),
    {
        self.publish
    }

    pub closed spec fn cancelled_spec(self) -> Self {
        Self { publish: false, ..self }
    }

    /// Demote a pending external write from `Publish` to `Abort` while it is still
    /// in flight; the frame will be discarded back to `ready_queue` once hardware
    /// confirms the write event has retired.
    #[inline]
    pub fn cancel_to_abort(&mut self)
        ensures
            final(self).frame_spec() == old(self).frame_spec(),
            final(self).version_spec() == old(self).version_spec(),
            final(self).key_spec() == old(self).key_spec(),
            final(self).ticket_spec() == old(self).ticket_spec(),
            final(self).timeline_spec() == old(self).timeline_spec(),
            !final(self).publish_spec(),
            *final(self) == old(self).cancelled_spec(),
    {
        self.publish = false;
    }

    pub open(crate) spec fn issued_by<'a, T: ByteTransport, D: DeviceBackend<'a, Event = E>>(
        &self,
        engine: &DistributedEngine<'a, T, D>,
    ) -> bool {
        self.core_id == engine.core.runtime_id()
    }

    pub open(crate) spec fn valid_for<'a, T: ByteTransport, D: DeviceBackend<'a, Event = E>>(
        &self,
        engine: &DistributedEngine<'a, T, D>,
    ) -> bool {
        let c = engine.core;
        let f = self.frame;
        let v = self.version;
        let s = self.ticket.sequence();
        let cert = self.put_proof@.certificate;
        &&& self.issued_by(engine)
        &&& engine.device.spec_ref() matches Some(dev) && dev.owns_device(f) && self.tier
            == dev.device_tier_spec() && self.timeline != dev.timeline_id_spec()
        &&& self.timeline != engine.host.timeline
        &&& (self.timeline as int) < c.timelines_spec().kinds_spec().len()
        &&& !(c.timelines_spec().kinds_spec()[self.timeline as int] is Host)
        &&& !(c.timelines_spec().kinds_spec()[self.timeline as int] is IoUring)
        &&& !(c.timelines_spec().kinds_spec()[self.timeline as int] is RdmaQueuePair)
        &&& self.ticket != Ticket::NONE
        &&& self.ticket.timeline_id() == self.timeline
        &&& c.timelines_spec().issued(self.timeline, s)
        &&& f.0 < c.frames_spec().metas_spec().len()
        &&& c.frames_spec().meta(f).state == STATE_INITIALIZING
        &&& !c.frames_spec().meta(f).queued()
        &&& c.frames_spec().meta(f).last_write_ticket == self.ticket
        &&& c.frames_spec().frame(f).tier == self.tier
        &&& c.frames_spec().frame(f).slot == self.slot@
        &&& c.frames_spec().frame(f).bound_key == Some(self.key)
        &&& c.frames_spec().frame(f).bound_version == Some(v)
        &&& v.origin_node == c.node_id_spec() && v.seq < c.next_version_seq_spec()
        &&& self.version_name@.instance_id() == cluster_version_instance_id()
        &&& self.version_name@.element() == (v.origin_node as NodeId, v.seq)
        &&& c.frames_spec().frame(f).token matches Some(tok) && {
            &&& slot_is_owned(tok, c.instance_id(), self.slot@.loc)
            &&& slot_frontier(tok).readers.is_empty()
            &&& slot_frontier(tok).last_writer == Some(cert.writer)
        }
        &&& cert.slot == self.slot@
        &&& cert.bytes.len() == self.slot@.slot_len
        &&& cert.writer == c.timelines_spec().events_spec()@[(self.timeline, s)]
        &&& self.put_proof@.events == seq![cert.writer]
        &&& cert.writer.source.succeeds_on_observe()
        &&& self.put_proof@.pending(c.ledger_spec()@, c.node())
        &&& self.event.well_formed()
        &&& self.event.observer_spec() == c.node()
        &&& self.event.infos_spec().instance_id() == c.instance_id()
        &&& c.timelines_spec().prefix_in(
            self.timeline,
            s,
            closure_from(self.event.infos_spec().map(), self.event.recorded_spec()),
        )
    }
}

/// Outcome of non-blocking `DistributedEngine::poll_external_gpu_write`.
pub enum ExternalWritePoll<E: DeviceEvent> {
    Pending(PendingExternalDeviceWrite<E>),
    Published { frame: FrameId, version: VersionId, event: E },
    Aborted { frame: FrameId, event: E },
}

proof fn lemma_core_wf_same_submitted_map(before: &CacheCore, after: &CacheCore)
    requires
        before.well_formed(),
        after.node_id_spec() == before.node_id_spec(),
        after.tiers_spec() == before.tiers_spec(),
        after.timelines_spec() == before.timelines_spec(),
        after.frames_spec() == before.frames_spec(),
        after.catalog_spec() == before.catalog_spec(),
        after.version_seq_start_spec() == before.version_seq_start_spec(),
        after.next_version_seq_spec() == before.next_version_seq_spec(),
        after.version_seq_limit_spec() == before.version_seq_limit_spec(),
        after.active_leases_spec() == before.active_leases_spec(),
        after.free_lease_slots_spec() == before.free_lease_slots_spec(),
        after.lease_generation_spec() == before.lease_generation_spec(),
        after.spec_spec() == before.spec_spec(),
        after.version_registry_spec() == before.version_registry_spec(),
        after.ledger_spec()@.submitted.instance_id()
            == before.ledger_spec()@.submitted.instance_id(),
        after.ledger_spec()@.submitted.map() == before.ledger_spec()@.submitted.map(),
        after.ledger_spec()@.knows == before.ledger_spec()@.knows,
        after.ledger_spec()@.succeeded == before.ledger_spec()@.succeeded,
        after.ledger_spec()@.revoked == before.ledger_spec()@.revoked,
    ensures
        after.well_formed(),
        after.citations() == before.citations(),
{
    assert(after.citations() =~= before.citations());
    assert(after.ledger_spec()@.valid(after.instance_id(), after.node()));
    assert(complete_receipts(after.ledger_spec()@));
    assert(after.timelines_spec().well_formed(
        after.instance_id(),
        after.node(),
        &after.ledger_spec()@,
    ));
    assert(after.kernel_view().extends(before.kernel_view()));
    after.frames_spec().lemma_timeline_progress(before.kernel_view(), after.kernel_view());
    assert forall|f: FrameId|
        f.0 < after.frames_spec().metas_spec().len() && (#[trigger] after.frames_spec().meta(
            f,
        )).state == STATE_PUBLISHED implies {
        let g = after.frames_spec().frame(f);
        g.cert matches Some(cert) && {
            &&& replica_valid(after.ledger_spec()@, after.node(), cert)
            &&& event_succeeded(after.ledger_spec()@, after.node(), cert.writer)
            &&& after.ledger_spec()@.citations(after.node()).contains(cert.writer)
            &&& g.bound_version matches Some(ver)
            &&& after.frames_spec().versions_spec()@.contains_key(ver)
            &&& after.frames_spec().versions_spec()@[ver] == cert.bytes
        }
    } by {
        assert(before.frames_spec().valid_frame(f, before.kernel_view()));
        let cert = before.frames_spec().frame(f).cert.unwrap();
        replica_survives_disjoint_writes(
            before.ledger_spec()@,
            after.ledger_spec()@,
            after.node(),
            cert,
        );
    }
}

proof fn lemma_closure_step(
    old_infos: IMap<TransferEvent, EventInfo<TransferDomain>>,
    old_tail: ISet<TransferEvent>,
    extra_infos: IMap<TransferEvent, EventInfo<TransferDomain>>,
    extra_set: ISet<TransferEvent>,
    ev: TransferEvent,
    new_info: EventInfo<TransferDomain>,
)
    requires
        old_infos.submap_of(extra_infos),
        old_tail.subset_of(old_infos.dom()),
        new_info.preds == closure_from(
            old_infos.union_prefer_right(extra_infos),
            old_tail.union(extra_set),
        ),
    ensures
        closure_from(old_infos, old_tail).subset_of(
            closure_from(IMap::empty().insert(ev, new_info), ISet::empty().insert(ev)),
        ),
        closure_from(IMap::empty().insert(ev, new_info), ISet::empty().insert(ev)).contains(ev),
{
    let merged = old_infos.union_prefer_right(extra_infos);
    let new_infos = IMap::empty().insert(ev, new_info);
    let new_tail = ISet::empty().insert(ev);
    assert(closure_from(new_infos, new_tail).contains(ev));
    assert forall|x: TransferEvent| #[trigger]
        closure_from(old_infos, old_tail).contains(x) implies closure_from(
        new_infos,
        new_tail,
    ).contains(x) by {
        if old_tail.contains(x) {
            assert(old_tail.union(extra_set).contains(x));
            assert(new_info.preds.contains(x));
        } else {
            let m = choose|m: TransferEvent|
                old_tail.contains(m) && (#[trigger] old_infos[m]).preds.contains(x);
            assert(old_tail.union(extra_set).contains(m));
            assert(merged[m] == old_infos[m]);
            assert(new_info.preds.contains(x));
        }
        assert(new_tail.contains(ev) && new_infos[ev].preds.contains(x));
    }
}

proof fn lemma_closure_step_direct(
    old_infos: IMap<TransferEvent, EventInfo<TransferDomain>>,
    old_tail: ISet<TransferEvent>,
    ev: TransferEvent,
    new_info: EventInfo<TransferDomain>,
)
    requires
        new_info.preds == closure_from(old_infos, old_tail),
    ensures
        closure_from(old_infos, old_tail).subset_of(
            closure_from(IMap::empty().insert(ev, new_info), ISet::empty().insert(ev)),
        ),
        closure_from(IMap::empty().insert(ev, new_info), ISet::empty().insert(ev)).contains(ev),
{
    let new_infos = IMap::empty().insert(ev, new_info);
    let new_tail = ISet::empty().insert(ev);
    assert(closure_from(new_infos, new_tail).contains(ev));
    assert forall|x: TransferEvent| #[trigger]
        closure_from(old_infos, old_tail).contains(x) implies closure_from(
        new_infos,
        new_tail,
    ).contains(x) by {
        assert(new_tail.contains(ev) && new_infos[ev].preds.contains(x));
    }
}

impl<'a, T: ByteTransport, D: DeviceBackend<'a>> DistributedEngine<'a, T, D> {
    /// Rebind the `ObjectKey` of an unparked `HostWriteReservation` before committing
    /// (for example from a placeholder reservation key to a finalized content key).
    pub fn rebind_host_write_key(
        &mut self,
        reservation: &mut HostWriteReservation,
        final_key: ObjectKey,
    ) -> (r: Result<(), CoreError>)
        requires
            old(self).well_formed(),
            old(reservation).issued_by(old(self)) ==> old(reservation).valid_for(old(self)),
        ensures
            final(self).well_formed(),
            final(self).host_spec() == old(self).host_spec(),
            final(self).device_spec() == old(self).device_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).peers_spec() == old(self).peers_spec(),
            final(self).core_spec().spec_spec() == old(self).core_spec().spec_spec(),
            final(self).core_spec().frames_spec().preserves_initializing(
                &old(self).core_spec().frames_spec(),
                Some(old(reservation).handle_spec().frame),
            ),
            r.is_ok() ==> final(reservation).valid_for(final(self))
                && final(reservation).handle_spec().key == final_key
                && final(reservation).handle_spec().frame == old(reservation).handle_spec().frame
                && final(reservation).handle_spec().version == old(
                reservation,
            ).handle_spec().version,
            r.is_err() ==> *final(self) == *old(self) && *final(reservation) == *old(reservation),
    {
        hide(CacheCore::well_formed);
        if reservation.core_id != self.core.runtime_id() {
            return Err(CoreError::InvalidArgument);
        }
        let ghost before = *self;
        let ghost frame = reservation.handle.frame;
        let ghost version = reservation.handle.version;
        proof {
            Self::lemma_reserved_version_unbound(
                &before,
                version,
                self.core.borrow_version_registry().tracked_borrow(),
                self.pending_device_bindings.borrow(),
                reservation.version_name.borrow(),
            );
            assert(!before.core.frames_spec().versions_spec()@.contains_key(version));
        }
        self.core.rebind_initializing_key(&mut reservation.handle, final_key);
        proof {
            lemma_core_wf_facts(&before.core);
            lemma_core_wf_facts(&self.core);
            let fp = CoreFootprint {
                touched_init_frames: ISet::empty().insert(frame),
                ..CoreFootprint::preserve_all(None, None)
            };
            lemma_core_transition_after_retirement(&before.core, &self.core, fp, Some(frame), None);
            Self::lemma_preserve_siblings(
                &before.core,
                &self.core,
                fp,
                self.host,
                &self.host_ctx,
                &self.device,
                &self.nvme,
                self.peers@,
            );
            assert(self.core.all_versions_bound()) by {
                reveal(FrameTable::same_directory);
            }
        }
        Ok(())
    }

    /// Reserve a ready GPU VRAM frame for an external direct write (such as an
    /// inference kernel writing directly into an adopted CUDA VMM state pool).
    pub fn begin_gpu_write(&mut self, key: ObjectKey) -> (r: Result<GpuWriteReservation, CoreError>)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).host_spec() == old(self).host_spec(),
            final(self).device_spec() == old(self).device_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).peers_spec() == old(self).peers_spec(),
            final(self).core_spec().spec_spec() == old(self).core_spec().spec_spec(),
            final(self).core_spec().frames_spec().preserves_initializing(
                &old(self).core_spec().frames_spec(),
                None,
            ),
            r matches Ok(res) ==> res.valid_for(final(self)) && res.handle_spec().key == key,
            r is Err ==> *final(self) == *old(self),
    {
        hide(CacheCore::well_formed);
        let Some(gpu_tier) = self.device.device_tier_id() else {
            return Err(CoreError::UnsupportedTier);
        };
        let ghost before = self.core;
        let (handle, token) = self.core.begin_write(gpu_tier, key)?;
        let tracked version_name;
        proof {
            reveal(CacheCore::well_formed);
            version_name = self.core.reserve_version_name(handle.version);
        }
        let (device_addr, frame_size) = {
            let Some(dev) = self.device.as_ref() else {
                proof {
                    assert(false);
                }
                return Err(CoreError::UnsupportedTier);
            };
            proof {
                lemma_core_wf_facts(&self.core);
                lemma_core_transition_no_event(&before, &self.core, None, None);
                Self::lemma_preserve_siblings(
                    &before,
                    &self.core,
                    CoreFootprint::preserve_all(None, None),
                    self.host,
                    &self.host_ctx,
                    &self.device,
                    &self.nvme,
                    self.peers@,
                );
                dev.lemma_device_layout(&self.core);
                lemma_slab_owns_tier_frame(
                    &self.core,
                    dev.device_tier_spec(),
                    dev.device_first_frame_spec(),
                    dev.device_num_frames_spec(),
                    dev.buffer_spec().reg_space(),
                    handle.frame,
                );
                dev.lemma_frame_ownership(handle.frame);
                assert(self.core.all_versions_bound()) by {
                    reveal(FrameTable::same_directory);
                }
            }
            let Some(slice) = dev.device_frame_slice(handle.frame) else {
                proof {
                    assert(false);
                }
                return Err(CoreError::UnsupportedTier);
            };
            (slice.device_addr(), slice.len())
        };
        Ok(
            GpuWriteReservation {
                core_id: self.core.runtime_id(),
                handle,
                token,
                version_name: Tracked(version_name),
                device_addr,
                frame_size,
            },
        )
    }

    /// Rebind the `ObjectKey` of an unparked `GpuWriteReservation` before parking.
    pub fn rebind_gpu_write_key(
        &mut self,
        reservation: &mut GpuWriteReservation,
        final_key: ObjectKey,
    ) -> (r: Result<(), CoreError>)
        requires
            old(self).well_formed(),
            old(reservation).issued_by(old(self)) ==> old(reservation).valid_for(old(self)),
        ensures
            final(self).well_formed(),
            final(self).host_spec() == old(self).host_spec(),
            final(self).device_spec() == old(self).device_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).peers_spec() == old(self).peers_spec(),
            final(self).core_spec().spec_spec() == old(self).core_spec().spec_spec(),
            final(self).core_spec().frames_spec().preserves_initializing(
                &old(self).core_spec().frames_spec(),
                Some(old(reservation).handle_spec().frame),
            ),
            r.is_ok() ==> final(reservation).valid_for(final(self))
                && final(reservation).handle_spec().key == final_key
                && final(reservation).handle_spec().frame == old(reservation).handle_spec().frame
                && final(reservation).handle_spec().version == old(
                reservation,
            ).handle_spec().version,
            r.is_err() ==> *final(self) == *old(self) && *final(reservation) == *old(reservation),
    {
        hide(CacheCore::well_formed);
        if reservation.core_id != self.core.runtime_id() {
            return Err(CoreError::InvalidArgument);
        }
        let ghost before = *self;
        let ghost frame = reservation.handle.frame;
        let ghost version = reservation.handle.version;
        proof {
            Self::lemma_reserved_version_unbound(
                &before,
                version,
                self.core.borrow_version_registry().tracked_borrow(),
                self.pending_device_bindings.borrow(),
                reservation.version_name.borrow(),
            );
            assert(!before.core.frames_spec().versions_spec()@.contains_key(version));
        }
        self.core.rebind_initializing_key(&mut reservation.handle, final_key);
        proof {
            lemma_core_wf_facts(&before.core);
            lemma_core_wf_facts(&self.core);
            let fp = CoreFootprint {
                touched_init_frames: ISet::empty().insert(frame),
                ..CoreFootprint::preserve_all(None, None)
            };
            lemma_core_transition_after_retirement(&before.core, &self.core, fp, Some(frame), None);
            Self::lemma_preserve_siblings(
                &before.core,
                &self.core,
                fp,
                self.host,
                &self.host_ctx,
                &self.device,
                &self.nvme,
                self.peers@,
            );
            assert(self.core.all_versions_bound()) by {
                reveal(FrameTable::same_directory);
            }
        }
        Ok(())
    }

    /// Return an unparked GPU frame directly to `ready_queue` when no asynchronous
    /// writes are in flight against it.
    pub fn abort_gpu_write(&mut self, reservation: GpuWriteReservation)
        requires
            old(self).well_formed(),
            reservation.issued_by(old(self)) ==> reservation.valid_for(old(self)),
        ensures
            final(self).well_formed(),
            final(self).host_spec() == old(self).host_spec(),
            final(self).device_spec() == old(self).device_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).peers_spec() == old(self).peers_spec(),
            final(self).core_spec().spec_spec() == old(self).core_spec().spec_spec(),
            final(self).core_spec().frames_spec().preserves_initializing(
                &old(self).core_spec().frames_spec(),
                Some(reservation.handle_spec().frame),
            ),
            reservation.issued_by(old(self)) ==> {
                let meta = final(self).core_spec().frames_spec().meta(
                    reservation.handle_spec().frame,
                );
                &&& meta.state == STATE_EMPTY
                &&& meta.queued()
            },
    {
        hide(CacheCore::well_formed);
        if reservation.core_id != self.core.runtime_id() {
            return;
        }
        let ghost before = *self;
        let ghost frame = reservation.handle.frame;
        let ghost version = reservation.handle.version;
        let ghost fp = CoreFootprint {
            touched_init_frames: ISet::empty().insert(frame),
            ..CoreFootprint::preserve_all(None, None)
        };
        proof {
            Self::lemma_reserved_version_unbound(
                &before,
                version,
                self.core.borrow_version_registry().tracked_borrow(),
                self.pending_device_bindings.borrow(),
                reservation.version_name.borrow(),
            );
            assert(!before.core.frames_spec().versions_spec()@.contains_key(version));
        }
        self.core.abort_write(reservation.handle, reservation.token);
        proof {
            lemma_core_wf_facts(&before.core);
            lemma_core_wf_facts(&self.core);
            lemma_core_transition_after_retirement(&before.core, &self.core, fp, Some(frame), None);
            Self::lemma_preserve_siblings(
                &before.core,
                &self.core,
                fp,
                self.host,
                &self.host_ctx,
                &self.device,
                &self.nvme,
                self.peers@,
            );
            assert(self.core.all_versions_bound()) by {
                reveal(FrameTable::same_directory);
            }
        }
    }

    /// Park an asynchronous external GPU write on a caller compute stream `stream`,
    /// recording `event` on `stream` so `poll_external_gpu_write` can observe completion
    /// without blocking and either publish (when `publish == true`) or abort the frame.
    pub fn park_external_gpu_write(
        &mut self,
        reservation: GpuWriteReservation,
        stream: &mut D::Stream,
        timeline: TimelineId,
        mut event: D::Event,
        publish: bool,
        Tracked(instance): Tracked<&TransferInstance>,
    ) -> (r: Result<
        PendingExternalDeviceWrite<D::Event>,
        (CoreError, GpuWriteReservation, D::Event),
    >)
        requires
            old(self).well_formed(),
            instance.id() == old(self).core_spec().instance_id(),
            reservation.issued_by(old(self)) ==> reservation.valid_for(old(self)),
            old(stream).well_formed(),
            old(stream).source().id() == instance.id(),
            old(stream).source().node() == old(self).core_spec().node(),
            old(stream).source_kind_valid(),
            old(self).device_spec().spec_ref() matches Some(dev) ==> old(stream).source().source()
                != dev.event_source_spec(),
            source_fresh_for_ledger(old(stream).source(), old(self).core_spec().ledger_spec()@),
            old(stream).infos().map().submap_of(
                old(self).core_spec().ledger_spec()@.submitted.map(),
            ),
            old(stream).tail().subset_of(old(stream).infos().dom()),
            (timeline as usize) < old(self).core_spec().timelines_spec().next_seq_spec().len()
                && old(self).core_spec().timelines_spec().next_seq_spec()[timeline as int] > 1
                ==> old(self).core_spec().timelines_spec().prefix_in(
                timeline,
                (old(self).core_spec().timelines_spec().next_seq_spec()[timeline as int]
                    - 1) as u64,
                closure_from(old(stream).infos().map(), old(stream).tail()),
            ),
            event.well_formed(),
            event.device_spec() == old(stream).device_spec(),
            event.observer_spec() == old(self).core_spec().node(),
            event.infos_spec().instance_id() == instance.id(),
        ensures
            final(self).well_formed(),
            final(self).host_spec() == old(self).host_spec(),
            final(self).device_spec() == old(self).device_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).peers_spec() == old(self).peers_spec(),
            final(self).core_spec().spec_spec() == old(self).core_spec().spec_spec(),
            match r {
                Err(_) => *final(self) == *old(self) && *final(stream) == *old(stream),
                Ok(pending) => {
                    &&& pending.valid_for(final(self))
                    &&& pending.frame_spec() == reservation.handle_spec().frame
                    &&& pending.version_spec() == reservation.handle_spec().version
                    &&& pending.key_spec() == reservation.handle_spec().key
                    &&& pending.timeline_spec() == timeline
                    &&& pending.publish_spec() == publish
                    &&& final(stream).well_formed()
                    &&& final(stream).device_spec() == old(stream).device_spec()
                    &&& final(stream).timeline_kind_spec() == old(stream).timeline_kind_spec()
                    &&& final(stream).source_kind_valid()
                    &&& final(stream).source().source() == old(stream).source().source()
                    &&& final(stream).source().node() == old(stream).source().node()
                    &&& final(stream).source().id() == instance.id()
                    &&& source_fresh_for_ledger(
                        final(stream).source(),
                        final(self).core_spec().ledger_spec()@,
                    )
                    &&& final(stream).infos().map().submap_of(
                        final(self).core_spec().ledger_spec()@.submitted.map(),
                    )
                    &&& final(stream).tail().subset_of(final(stream).infos().dom())
                    &&& final(self).core_spec().timelines_spec().prefix_in(
                        timeline,
                        pending.ticket_spec().sequence(),
                        closure_from(final(stream).infos().map(), final(stream).tail()),
                    )
                    &&& final(self).core_spec().timelines_spec().next_seq_spec()[timeline as int]
                        == pending.ticket_spec().sequence() + 1
                },
            },
    {
        hide(CacheCore::well_formed);
        hide(replica_valid);
        hide(complete_receipts);
        if reservation.core_id != self.core.runtime_id() {
            return Err((CoreError::InvalidArgument, reservation, event));
        }
        let Some(dev_tier) = self.device.device_tier_id() else {
            return Err((CoreError::UnsupportedTier, reservation, event));
        };
        if !is_caller_device_timeline::<D>(&self.core, timeline, stream) {
            return Err((CoreError::InvalidArgument, reservation, event));
        }
        proof {
            lemma_core_wf_facts(&self.core);
        }
        if timeline == self.host.timeline {
            return Err((CoreError::InvalidArgument, reservation, event));
        }
        {
            let Some(dev) = self.device.as_ref() else {
                return Err((CoreError::UnsupportedTier, reservation, event));
            };
            if timeline == dev.timeline_id() || stream.runtime_id() == dev.stream().runtime_id()
                || stream.device_id() != dev.device() || reservation.handle.tier.0 != dev_tier.0 {
                return Err((CoreError::InvalidArgument, reservation, event));
            }
        }
        if self.core.timelines().next_sequences()[timeline as usize] > MAX_TICKET_SEQ {
            return Err((CoreError::SequenceExhausted, reservation, event));
        }
        if !can_bind_caller_device_stream(&self.caller_device_streams, timeline, stream) {
            return Err((CoreError::InvalidArgument, reservation, event));
        }
        let ghost before = *self;
        let ghost before_stream = *stream;
        let ghost before_ledger = self.core.ledger_spec()@;
        let ghost cited = self.core.citations();
        let frame = reservation.handle.frame;
        let tier = reservation.handle.tier;
        let key = reservation.handle.key;
        let version = reservation.handle.version;
        let ghost slot = reservation.handle.slot@;
        proof {
            Self::lemma_reserved_version_unbound(
                &before,
                version,
                self.core.borrow_version_registry().tracked_borrow(),
                self.pending_device_bindings.borrow(),
                reservation.version_name.borrow(),
            );
            assert(!before.core.frames_spec().versions_spec()@.contains_key(version));
        }

        // Borrow destination slice and record the external write on `stream`.
        let tracked mut tok = reservation.token.get();
        let write_res = {
            let Some(dev) = self.device.as_ref() else {
                proof {
                    assert(false);
                }
                return Err(
                    (
                        CoreError::UnsupportedTier,
                        GpuWriteReservation {
                            core_id: reservation.core_id,
                            handle: reservation.handle,
                            token: Tracked(tok),
                            version_name: reservation.version_name,
                            device_addr: reservation.device_addr,
                            frame_size: reservation.frame_size,
                        },
                        event,
                    ),
                );
            };
            proof {
                dev.lemma_device_layout(&before.core);
                dev.lemma_frame_ownership(frame);
                lemma_slab_frame_slot(
                    &before.core,
                    dev.device_tier_spec(),
                    dev.device_first_frame_spec(),
                    dev.device_num_frames_spec(),
                    dev.buffer_spec().reg_space(),
                    frame,
                );
            }
            let Some(dst_slice) = dev.device_frame_slice(frame) else {
                proof {
                    assert(false);
                }
                return Err(
                    (
                        CoreError::UnsupportedTier,
                        GpuWriteReservation {
                            core_id: reservation.core_id,
                            handle: reservation.handle,
                            token: Tracked(tok),
                            version_name: reservation.version_name,
                            device_addr: reservation.device_addr,
                            frame_size: reservation.frame_size,
                        },
                        event,
                    ),
                );
            };
            proof {
                assert(dst_slice.slot_ref() == slot);
                assert(slot.is_full());
                assert(dst_slice.is_on_device(stream.device_spec()));
                let merged = stream.infos().map().union_prefer_right(
                    before.core.ledger_spec()@.submitted.map(),
                );
                assert(merged =~= before.core.ledger_spec()@.submitted.map());
                let waits = stream.tail().union(cited);
                assert(waits.subset_of(merged.dom()));
                assert(cited.subset_of(closure_from(merged, waits))) by {
                    assert forall|x: TransferEvent| #[trigger]
                        cited.contains(x) implies closure_from(merged, waits).contains(x) by {
                        assert(waits.contains(x));
                    }
                }
                assert(write_admitted(slot_frontier(tok), closure_from(merged, waits)));
            }
            let tracked ledger_ref = self.core.borrow_ledger_mut();
            D::record_external_device_write(
                stream,
                &mut event,
                Tracked(instance),
                &dst_slice,
                Tracked(&mut tok),
                Tracked(&mut ledger_ref.submitted),
                Tracked(&ledger_ref.knows),
                Ghost(cited),
            )
        };
        let (Ghost(ev), Tracked(receipt), Ghost(bytes)) = match write_res {
            Ok(triple) => triple,
            Err(e) => {
                proof {
                    assert(self.core == before.core);
                }
                return Err(
                    (
                        e,
                        GpuWriteReservation {
                            core_id: reservation.core_id,
                            handle: reservation.handle,
                            token: Tracked(tok),
                            version_name: reservation.version_name,
                            device_addr: reservation.device_addr,
                            frame_size: reservation.frame_size,
                        },
                        event,
                    ),
                );
            },
        };
        let _ = bind_caller_device_stream(&mut self.caller_device_streams, timeline, stream);

        proof {
            lemma_core_wf_same_submitted_map(&before.core, &self.core);
            assert(receipt.key() == ev);
            assert(ev.source == before_stream.source().source());
            assert(!before_ledger.submitted.dom().contains(ev));
            assert(receipt.value().preds.subset_of(before_ledger.submitted.dom())) by {
                let merged = before_stream.infos().map().union_prefer_right(
                    before_ledger.submitted.map(),
                );
                assert(merged =~= before_ledger.submitted.map());
                let waits = before_stream.tail().union(cited);
                assert forall|x: TransferEvent| #[trigger]
                    receipt.value().preds.contains(
                        x,
                    ) implies before_ledger.submitted.dom().contains(x) by {
                    if !waits.contains(x) {
                        let m = choose|m: TransferEvent|
                            waits.contains(m) && (#[trigger] merged[m]).preds.contains(x);
                        assert(before_ledger.submitted.dom().contains(m));
                        reveal(complete_receipts);
                        assert(before_ledger.submitted.map()[m].preds.subset_of(
                            before_ledger.submitted.dom(),
                        ));
                    }
                }
            }
            assert(before.core.disjoint_from_published(receipt.value().access.writes)) by {
                assert(receipt.value().access.writes =~= ISet::empty().insert(slot.loc));
                lemma_core_frames_separated(&before.core);
                assert forall|f: FrameId|
                    f.0 < before.core.frames_spec().metas_spec().len() && (
                    #[trigger] before.core.frames_spec().meta(f)).state
                        == STATE_PUBLISHED implies !receipt.value().access.writes.contains(
                    before.core.frames_spec().frame(f).slot.loc,
                ) by {
                    assert(f != frame);
                    if f.0 < frame.0 {
                        assert(before.core.frames_spec().frame(f).slot.loc
                            != before.core.frames_spec().frame(frame).slot.loc);
                    } else {
                        assert(before.core.frames_spec().frame(frame).slot.loc
                            != before.core.frames_spec().frame(f).slot.loc);
                    }
                }
            }
            before_stream.lemma_source_kind();
            assert(ev.source.succeeds_on_observe());
        }
        let ticket = self.core.issue_ticket(timeline, Tracked(receipt)).unwrap();
        let ghost after_ticket_core = self.core;
        let ghost put_proof;
        proof {
            lemma_core_wf_facts(&after_ticket_core);
            assert(after_ticket_core.ledger_spec()@.submitted.dom()
                =~= before_ledger.submitted.dom().insert(ev));
            put_proof =
            PendingPutProof::direct_write(
                before_ledger,
                after_ticket_core.ledger_spec()@,
                after_ticket_core.node(),
                ev,
                slot,
                bytes,
            );
            assert(after_ticket_core.timelines_spec().ticket_covers(ticket, ev)) by {
                assert(after_ticket_core.timelines_spec().issued(timeline, ticket.sequence()));
                assert(after_ticket_core.timelines_spec().events_spec()@[(
                    timeline,
                    ticket.sequence(),
                )] == ev);
            }
        }
        self.core.park_write(reservation.handle, Tracked(tok), ticket);
        proof {
            lemma_core_wf_facts(&self.core);
            lemma_core_frames_separated(&before.core);
            let ghost src = before_stream.source().source();
            let ghost fp = CoreFootprint {
                touched_init_frames: ISet::empty().insert(frame),
                written_init_frames: ISet::empty().insert(frame),
                ..CoreFootprint::preserve_all(Some(timeline), Some(src))
            };
            assert(core_transition(&before.core, &self.core, fp)) by {
                reveal(core_transition);
                reveal(FrameTable::same_directory);
                assert(self.core.frames_spec().same_layout(&before.core.frames_spec()));
                assert(self.core.frames_spec().preserves_fenced_leases(&before.core.frames_spec()));
                assert(self.core.frames_spec().preserves_initializing(
                    &before.core.frames_spec(),
                    Some(frame),
                ));
                assert(fenced_shares_preserved(&before.core, &self.core, fp.touched_fenced_shares));
                assert(self.core.frames_spec().versions_spec()@
                    == before.core.frames_spec().versions_spec()@);
                assert(revoked_submap(
                    before.core.ledger_spec()@.revoked,
                    self.core.ledger_spec()@.revoked,
                ));
                assert forall|e: TransferEvent| #[trigger]
                    self.core.ledger_spec()@.submitted.dom().contains(e)
                        && !before.core.ledger_spec()@.submitted.dom().contains(e) implies e.source
                    == src && forall|f: FrameId|
                    f != frame && f.0 < before.core.frames_spec().metas_spec().len() && (
                    #[trigger] before.core.frames_spec().meta(f)).state == STATE_INITIALIZING
                        ==> !self.core.ledger_spec()@.submitted.map()[e].access.writes.contains(
                        before.core.frames_spec().frame(f).slot.loc,
                    ) by {
                    assert(e == ev);
                    assert forall|f: FrameId|
                        f != frame && f.0 < before.core.frames_spec().metas_spec().len() && (
                        #[trigger] before.core.frames_spec().meta(f)).state
                            == STATE_INITIALIZING implies !self.core.ledger_spec()@.submitted.map()[ev].access.writes.contains(
                    before.core.frames_spec().frame(f).slot.loc) by {
                        if f.0 < frame.0 {
                            assert(before.core.frames_spec().frame(f).slot.loc
                                != before.core.frames_spec().frame(frame).slot.loc);
                        } else {
                            assert(before.core.frames_spec().frame(frame).slot.loc
                                != before.core.frames_spec().frame(f).slot.loc);
                        }
                    }
                }
            }
            before_stream.lemma_source_kind();
            Self::lemma_preserve_siblings(
                &before.core,
                &self.core,
                fp,
                self.host,
                &self.host_ctx,
                &self.device,
                &self.nvme,
                self.peers@,
            );
            assert(self.core.all_versions_bound()) by {
                reveal(FrameTable::same_directory);
            }
            lemma_closure_step(
                before_stream.infos().map(),
                before_stream.tail(),
                before_ledger.submitted.map(),
                cited,
                ev,
                receipt.value(),
            );
            assert(self.core.timelines_spec().prefix_in(
                timeline,
                ticket.sequence(),
                closure_from(stream.infos().map(), stream.tail()),
            )) by {
                let s = ticket.sequence();
                let new_cl = closure_from(stream.infos().map(), stream.tail());
                assert forall|q: u64| 1 <= q <= s implies new_cl.contains(
                    #[trigger] self.core.timelines_spec().events_spec()@[(timeline, q)],
                ) by {
                    if q == s {
                        assert(self.core.timelines_spec().events_spec()@[(timeline, s)] == ev);
                    } else {
                        assert(before.core.timelines_spec().next_seq_spec()[timeline as int] > 1);
                        assert(before.core.timelines_spec().events_spec()@[(timeline, q)]
                            == self.core.timelines_spec().events_spec()@[(timeline, q)]);
                        assert(closure_from(
                            before_stream.infos().map(),
                            before_stream.tail(),
                        ).contains(before.core.timelines_spec().events_spec()@[(timeline, q)]));
                    }
                }
            }
            assert(event.infos_spec().map() == stream.infos().map());
            assert(event.recorded_spec() == stream.tail());
            assert(source_fresh_for_ledger(stream.source(), self.core.ledger_spec()@));
            assert(stream.infos().map().submap_of(self.core.ledger_spec()@.submitted.map()));
        }

        Ok(
            PendingExternalDeviceWrite {
                core_id: self.core.runtime_id(),
                frame,
                tier,
                key,
                version,
                slot: Ghost(slot),
                timeline,
                ticket,
                event,
                put_proof: Ghost(put_proof),
                version_name: reservation.version_name,
                publish,
            },
        )
    }

    /// Non-blocking poll of a parked external GPU write. Returns `Pending` without
    /// mutating the engine when hardware has not yet retired `pending.event`; once
    /// observed complete, advances the caller timeline and either publishes the frame
    /// (binding its cluster `VersionBinding`) or aborts it back to `ready_queue`.
    pub fn poll_external_gpu_write(
        &mut self,
        pending: PendingExternalDeviceWrite<D::Event>,
        Tracked(instance): Tracked<&TransferInstance>,
    ) -> (r: Result<ExternalWritePoll<D::Event>, (CoreError, PendingExternalDeviceWrite<D::Event>)>)
        requires
            old(self).well_formed(),
            instance.id() == old(self).core_spec().instance_id(),
            pending.issued_by(old(self)) ==> pending.valid_for(old(self)),
        ensures
            final(self).well_formed(),
            final(self).host_spec() == old(self).host_spec(),
            final(self).device_spec() == old(self).device_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).peers_spec() == old(self).peers_spec(),
            match r {
                Err(_) => *final(self) == *old(self),
                Ok(ExternalWritePoll::Pending(_)) => *final(self) == *old(self),
                Ok(ExternalWritePoll::Published { frame, version, .. }) => {
                    &&& frame == pending.frame_spec()
                    &&& version == pending.version_spec()
                    &&& final(self).core_spec().frames_spec().meta(frame).state == STATE_PUBLISHED
                    &&& final(self).core_spec().has_version_binding(version)
                    &&& old(self).core_spec().spec_spec()@.versions_monotonic(
                        final(self).core_spec().spec_spec()@,
                    )
                },
                Ok(ExternalWritePoll::Aborted { frame, .. }) => {
                    &&& frame == pending.frame_spec()
                    &&& final(self).core_spec().frames_spec().meta(frame).state == STATE_EMPTY
                    &&& final(self).core_spec().frames_spec().meta(frame).queued()
                    &&& final(self).core_spec().spec_spec() == old(self).core_spec().spec_spec()
                },
            },
    {
        hide(CacheCore::well_formed);
        hide(replica_valid);
        hide(complete_receipts);
        if pending.core_id != self.core.runtime_id() {
            return Err((CoreError::InvalidArgument, pending));
        }
        let query_res = D::query_caller_event(&pending.event, Tracked(instance));
        let Tracked(knows) = match query_res {
            Ok(Some(k)) => k,
            Ok(None) => return Ok(ExternalWritePoll::Pending(pending)),
            Err(e) => return Err((e, pending)),
        };

        let ghost before = *self;
        let frame = pending.frame;
        let tier = pending.tier;
        let version = pending.version;
        let timeline = pending.timeline;
        let ticket = pending.ticket;
        let event = pending.event;
        let ghost put_proof = pending.put_proof@;
        let publish = pending.publish;

        // Advance caller timeline using the observed hardware completion knowledge.
        proof {
            lemma_core_wf_facts(&self.core);
        }
        if !self.core.timelines().is_retired(ticket) {
            self.core.mark_timeline_complete(timeline, ticket.seq(), Tracked(knows));
        }
        let ghost after_obs = self.core;

        proof {
            reveal(CacheCore::well_formed);
            lemma_core_wf_facts(&before.core);
            lemma_core_wf_facts(&after_obs);
            assert(before.core.timelines_spec().issued(timeline, ticket.sequence()));
            assert(after_obs.timelines_spec().retired(ticket));
            assert(after_obs.timelines_spec().observed(
                timeline,
                ticket.sequence(),
                after_obs.node(),
                after_obs.ledger_spec()@.knows,
            ));
            let w = put_proof.certificate.writer;
            assert(after_obs.timelines_spec().events_spec()@.contains_key(
                (timeline, ticket.sequence()),
            ));
            assert(after_obs.ledger_spec()@.submitted.dom().contains(w));
            assert(after_obs.ledger_spec()@.knows.set().contains((after_obs.node(), w)));
            assert(after_obs.citations().contains(w));
            assert(vericache_kernel::provenance::event_succeeded(
                after_obs.ledger_spec()@,
                after_obs.node(),
                w,
            ));
            assert(put_proof.observed(after_obs.ledger_spec()@, after_obs.node())) by {
                assert(put_proof.events == seq![w]);
            }
            assert(vericache_kernel::provenance::preserves_destination(
                before.core.ledger_spec()@,
                after_obs.ledger_spec()@,
                after_obs.node(),
                put_proof.certificate.slot.loc,
            ));
            put_proof.preserve(
                before.core.ledger_spec()@,
                after_obs.ledger_spec()@,
                after_obs.node(),
            );
        }

        if publish {
            proof {
                Self::lemma_reserved_version_unbound(
                    &before,
                    version,
                    self.core.borrow_version_registry().tracked_borrow(),
                    self.pending_device_bindings.borrow(),
                    pending.version_name.borrow(),
                );
                assert(!after_obs.frames_spec().versions_spec()@.contains_key(version));
            }
            let ghost cert;
            proof {
                cert = put_proof.certify(after_obs.ledger_spec()@, after_obs.node());
                assert(after_obs.frames_spec().frame(frame).completed_writes(cert));
            }
            self.core.publish_parked_write(frame, ticket, Ghost(cert));
            proof {
                lemma_core_wf_facts(&self.core);
                assert(self.core.version_registry_spec()@->Some_0.instance.id()
                    == cluster_version_instance_id()) by {
                    reveal(CacheCore::well_formed);
                }
            }
            let tracked binding =
                self.core.borrow_version_registry().tracked_borrow().instance.bind(
                (version.origin_node as NodeId, version.seq),
                cert.bytes,
                pending.version_name.get(),
            );
            self.core.register_version_binding(version, Tracked(binding));
            proof {
                lemma_core_wf_facts(&self.core);
                let fp = CoreFootprint::completion(
                    timeline,
                    ISet::empty().insert(frame),
                    ISet::empty(),
                    crate::backends::VersionFootprint::only(ISet::empty().insert(version)),
                );
                assert(core_transition(&before.core, &self.core, fp)) by {
                    reveal(core_transition);
                    assert(self.core.frames_spec().same_layout(&before.core.frames_spec()));
                    assert(self.core.frames_spec().preserves_fenced_leases(
                        &before.core.frames_spec(),
                    ));
                    assert(self.core.frames_spec().preserves_initializing(
                        &before.core.frames_spec(),
                        Some(frame),
                    ));
                    assert(fenced_shares_preserved(
                        &before.core,
                        &self.core,
                        fp.touched_fenced_shares,
                    ));
                    assert(before.core.frames_spec().versions_spec()@.submap_of(
                        self.core.frames_spec().versions_spec()@,
                    ));
                    assert forall|v: VersionId| #[trigger]
                        self.core.frames_spec().versions_spec()@.contains_key(v)
                            && !before.core.frames_spec().versions_spec()@.contains_key(
                            v,
                        ) implies fp.versions.allows(&before.core, v) by {
                        assert(v == version);
                    }
                }
                // Prove `frame` is disjoint from `self.device`'s internal pending puts
                // (different timeline!) and `self.nvme`'s pending ops (different tier!).
                if let Some(ref c) = self.device.spec_ref() {
                    c.lemma_device_layout(&before.core);
                    c.lemma_pending_put_model();
                    let puts = c.pending_puts_spec();
                    assert forall|i: int| 0 <= i < puts.len() implies (#[trigger] puts[i]).frame
                        != frame by {
                        c.lemma_pending_put_valid(&before.core, i);
                        assert(before.core.frames_spec().meta(
                            puts[i].frame,
                        ).last_write_ticket.timeline_id() == c.timeline_id_spec());
                        assert(before.core.frames_spec().meta(frame).last_write_ticket.timeline_id()
                            == timeline);
                    }
                    assert(device_puts_untouched(puts, &before.core, fp));
                }
                Self::lemma_preserve_siblings(
                    &before.core,
                    &self.core,
                    fp,
                    self.host,
                    &self.host_ctx,
                    &self.device,
                    &self.nvme,
                    self.peers@,
                );
                assert(self.core.all_versions_bound()) by {
                    assert forall|v: VersionId| #[trigger]
                        self.core.frames_spec().versions_spec()@.contains_key(
                            v,
                        ) implies self.core.has_version_binding(v) by {
                        if v != version {
                            assert(before.core.frames_spec().versions_spec()@.contains_key(v));
                        }
                    }
                }
            }
            Ok(ExternalWritePoll::Published { frame, version, event })
        } else {
            proof {
                assert(after_obs.frames_spec().frame(frame).writable(
                    after_obs.instance_id(),
                    after_obs.node(),
                    &after_obs.ledger_spec()@,
                    ISet::empty(),
                )) by {
                    assert(after_obs.citations().union(ISet::empty()) =~= after_obs.citations());
                }
            }
            self.core.abort_parked_write(frame, tier);
            proof {
                lemma_core_wf_facts(&self.core);
                let fp = CoreFootprint::completion(
                    timeline,
                    ISet::empty().insert(frame),
                    ISet::empty(),
                    crate::backends::VersionFootprint::unchanged(),
                );
                assert(core_transition(&before.core, &self.core, fp)) by {
                    reveal(core_transition);
                    reveal(FrameTable::same_directory);
                    assert(self.core.frames_spec().same_layout(&before.core.frames_spec()));
                    assert(self.core.frames_spec().preserves_fenced_leases(
                        &before.core.frames_spec(),
                    ));
                    assert(self.core.frames_spec().preserves_initializing(
                        &before.core.frames_spec(),
                        Some(frame),
                    ));
                    assert(fenced_shares_preserved(
                        &before.core,
                        &self.core,
                        fp.touched_fenced_shares,
                    ));
                }
                if let Some(ref c) = self.device.spec_ref() {
                    c.lemma_device_layout(&before.core);
                    c.lemma_pending_put_model();
                    let puts = c.pending_puts_spec();
                    assert forall|i: int| 0 <= i < puts.len() implies (#[trigger] puts[i]).frame
                        != frame by {
                        c.lemma_pending_put_valid(&before.core, i);
                        assert(before.core.frames_spec().meta(
                            puts[i].frame,
                        ).last_write_ticket.timeline_id() == c.timeline_id_spec());
                        assert(before.core.frames_spec().meta(frame).last_write_ticket.timeline_id()
                            == timeline);
                    }
                    assert(device_puts_untouched(puts, &before.core, fp));
                }
                Self::lemma_preserve_siblings(
                    &before.core,
                    &self.core,
                    fp,
                    self.host,
                    &self.host_ctx,
                    &self.device,
                    &self.nvme,
                    self.peers@,
                );
                assert(self.core.all_versions_bound()) by {
                    reveal(FrameTable::same_directory);
                }
            }
            Ok(ExternalWritePoll::Aborted { frame, event })
        }
    }

    /// Issue a trackable fence `Ticket` on caller compute stream `stream` and record
    /// `event` at that exact point in the stream (for Observed Reclamation of pages
    /// read by inference kernels on `stream`).
    pub fn record_caller_stream_fence(
        &mut self,
        stream: &mut D::Stream,
        timeline: TimelineId,
        event: &mut D::Event,
        Tracked(instance): Tracked<&TransferInstance>,
    ) -> (r: BackendResult<Ticket>)
        requires
            old(self).well_formed(),
            instance.id() == old(self).core_spec().instance_id(),
            old(stream).well_formed(),
            old(stream).source().id() == instance.id(),
            old(stream).source().node() == old(self).core_spec().node(),
            old(stream).source_kind_valid(),
            old(self).device_spec().spec_ref() matches Some(dev) ==> old(stream).source().source()
                != dev.event_source_spec(),
            source_fresh_for_ledger(old(stream).source(), old(self).core_spec().ledger_spec()@),
            old(stream).infos().map().submap_of(
                old(self).core_spec().ledger_spec()@.submitted.map(),
            ),
            old(stream).tail().subset_of(old(stream).infos().dom()),
            (timeline as usize) < old(self).core_spec().timelines_spec().next_seq_spec().len()
                && old(self).core_spec().timelines_spec().next_seq_spec()[timeline as int] > 1
                ==> old(self).core_spec().timelines_spec().prefix_in(
                timeline,
                (old(self).core_spec().timelines_spec().next_seq_spec()[timeline as int]
                    - 1) as u64,
                closure_from(old(stream).infos().map(), old(stream).tail()),
            ),
            old(event).well_formed(),
            old(event).device_spec() == old(stream).device_spec(),
            old(event).observer_spec() == old(self).core_spec().node(),
            old(event).infos_spec().instance_id() == instance.id(),
        ensures
            final(self).well_formed(),
            final(self).host_spec() == old(self).host_spec(),
            final(self).device_spec() == old(self).device_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).peers_spec() == old(self).peers_spec(),
            final(self).core_spec().spec_spec() == old(self).core_spec().spec_spec(),
            r matches Ok(ticket) ==> {
                &&& ticket != Ticket::NONE
                &&& ticket.timeline_id() == timeline
                &&& final(self).core_spec().timelines_spec().valid_ticket(ticket)
                &&& final(stream).well_formed()
                &&& final(stream).device_spec() == old(stream).device_spec()
                &&& final(stream).timeline_kind_spec() == old(stream).timeline_kind_spec()
                &&& final(stream).source_kind_valid()
                &&& final(stream).source().source() == old(stream).source().source()
                &&& final(stream).source().node() == old(stream).source().node()
                &&& final(stream).source().id() == instance.id()
                &&& source_fresh_for_ledger(
                    final(stream).source(),
                    final(self).core_spec().ledger_spec()@,
                )
                &&& final(stream).infos().map().submap_of(
                    final(self).core_spec().ledger_spec()@.submitted.map(),
                )
                &&& final(stream).tail().subset_of(final(stream).infos().dom())
                &&& final(event).well_formed()
                &&& final(event).device_spec() == old(stream).device_spec()
                &&& final(event).observer_spec() == final(self).core_spec().node()
                &&& final(event).infos_spec().instance_id() == instance.id()
                &&& final(self).core_spec().timelines_spec().prefix_in(
                    timeline,
                    ticket.sequence(),
                    closure_from(final(stream).infos().map(), final(stream).tail()),
                )
                &&& final(self).core_spec().timelines_spec().prefix_in(
                    timeline,
                    ticket.sequence(),
                    closure_from(final(event).infos_spec().map(), final(event).recorded_spec()),
                )
                &&& final(self).core_spec().timelines_spec().next_seq_spec()[timeline as int]
                    == ticket.sequence() + 1
            },
    {
        hide(CacheCore::well_formed);
        if !is_caller_device_timeline::<D>(&self.core, timeline, stream) {
            return Err(CoreError::InvalidArgument);
        }
        proof {
            lemma_core_wf_facts(&self.core);
        }
        let kinds = self.core.timelines().kinds();
        if (timeline as usize) >= kinds.len()
            || matches!(
                kinds[timeline as usize],
                TimelineKind::Host | TimelineKind::IoUring | TimelineKind::RdmaQueuePair { .. }
            ) {
            return Err(CoreError::InvalidArgument);
        }
        if timeline == self.host.timeline {
            return Err(CoreError::InvalidArgument);
        }
        if let Some(dev) = self.device.as_ref() {
            if timeline == dev.timeline_id() || stream.runtime_id() == dev.stream().runtime_id() {
                return Err(CoreError::InvalidArgument);
            }
        }
        if self.core.timelines().next_sequences()[timeline as usize] > MAX_TICKET_SEQ {
            return Err(CoreError::SequenceExhausted);
        }
        if !can_bind_caller_device_stream(&self.caller_device_streams, timeline, stream) {
            return Err(CoreError::InvalidArgument);
        }
        let ghost before = self.core;
        let ghost before_stream = *stream;
        let (Ghost(ev), Tracked(receipt)) = D::record_caller_stream_fence(
            stream,
            event,
            Tracked(instance),
        )?;
        let _ = bind_caller_device_stream(&mut self.caller_device_streams, timeline, stream);
        proof {
            assert(receipt.value().preds.subset_of(before.ledger_spec()@.submitted.dom())) by {
                assert forall|x: TransferEvent| #[trigger]
                    receipt.value().preds.contains(
                        x,
                    ) implies before.ledger_spec()@.submitted.dom().contains(x) by {
                    if !before_stream.tail().contains(x) {
                        let m = choose|m: TransferEvent|
                            before_stream.tail().contains(m) && (
                            #[trigger] before_stream.infos().map()[m]).preds.contains(x);
                        assert(before.ledger_spec()@.submitted.dom().contains(m));
                        assert(before.ledger_spec()@.submitted.map()[m]
                            == before_stream.infos().map()[m]);
                        reveal(complete_receipts);
                        assert(before.ledger_spec()@.submitted.map()[m].preds.subset_of(
                            before.ledger_spec()@.submitted.dom(),
                        ));
                    }
                }
            }
            assert(before.writes_disjoint_from_frames(receipt.value().access.writes));
        }
        let ticket = self.core.issue_ticket(timeline, Tracked(receipt))?;
        proof {
            lemma_core_wf_facts(&self.core);
            lemma_core_transition_external_event(&before, &self.core, Some(timeline), ev);
            before_stream.lemma_source_kind();
            Self::lemma_preserve_siblings(
                &before,
                &self.core,
                CoreFootprint::preserve_all(Some(timeline), Some(ev.source)),
                self.host,
                &self.host_ctx,
                &self.device,
                &self.nvme,
                self.peers@,
            );
            assert(self.core.all_versions_bound()) by {
                reveal(FrameTable::same_directory);
            }
            lemma_closure_step_direct(
                before_stream.infos().map(),
                before_stream.tail(),
                ev,
                receipt.value(),
            );
            assert(self.core.timelines_spec().prefix_in(
                timeline,
                ticket.sequence(),
                closure_from(stream.infos().map(), stream.tail()),
            )) by {
                let s = ticket.sequence();
                let new_cl = closure_from(stream.infos().map(), stream.tail());
                assert forall|q: u64| 1 <= q <= s implies new_cl.contains(
                    #[trigger] self.core.timelines_spec().events_spec()@[(timeline, q)],
                ) by {
                    if q == s {
                        assert(self.core.timelines_spec().events_spec()@[(timeline, s)] == ev);
                    } else {
                        assert(before.timelines_spec().next_seq_spec()[timeline as int] > 1);
                        assert(before.timelines_spec().events_spec()@[(timeline, q)]
                            == self.core.timelines_spec().events_spec()@[(timeline, q)]);
                        assert(closure_from(
                            before_stream.infos().map(),
                            before_stream.tail(),
                        ).contains(before.timelines_spec().events_spec()@[(timeline, q)]));
                    }
                }
            }
            assert(event.infos_spec().map() == stream.infos().map());
            assert(event.recorded_spec() == stream.tail());
            assert(source_fresh_for_ledger(stream.source(), self.core.ledger_spec()@));
            assert(stream.infos().map().submap_of(self.core.ledger_spec()@.submitted.map()));
        }
        Ok(ticket)
    }

    /// Non-blocking poll of a recorded caller-stream `event`; when hardware confirms
    /// completion, retires `ticket` (and all earlier tickets on `timeline`) in `CacheCore`.
    pub fn advance_caller_timeline_event(
        &mut self,
        event: &D::Event,
        timeline: TimelineId,
        ticket: Ticket,
        Tracked(instance): Tracked<&TransferInstance>,
    ) -> (r: BackendResult<bool>)
        requires
            old(self).well_formed(),
            event.well_formed(),
            instance.id() == old(self).core_spec().instance_id(),
            event.observer_spec() == old(self).core_spec().node(),
            event.infos_spec().instance_id() == instance.id(),
            ticket != Ticket::NONE ==> old(self).core_spec().timelines_spec().prefix_in(
                timeline,
                ticket.sequence(),
                closure_from(event.infos_spec().map(), event.recorded_spec()),
            ),
        ensures
            final(self).well_formed(),
            final(self).host_spec() == old(self).host_spec(),
            final(self).device_spec() == old(self).device_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).peers_spec() == old(self).peers_spec(),
            final(self).core_spec().spec_spec() == old(self).core_spec().spec_spec(),
            r == Ok(true) ==> final(self).core_spec().timelines_spec().retired(ticket),
    {
        hide(CacheCore::well_formed);
        proof {
            lemma_core_wf_facts(&self.core);
        }
        let kinds = self.core.timelines().kinds();
        if (timeline as usize) >= kinds.len()
            || matches!(
                kinds[timeline as usize],
                TimelineKind::Host | TimelineKind::IoUring | TimelineKind::RdmaQueuePair { .. }
            ) {
            return Err(CoreError::InvalidArgument);
        }
        if timeline == self.host.timeline {
            return Err(CoreError::InvalidArgument);
        }
        if let Some(dev) = self.device.as_ref() {
            if timeline == dev.timeline_id() {
                return Err(CoreError::InvalidArgument);
            }
        }
        if !ticket.is_none() && (ticket.timeline() != timeline
            || !self.core.timelines().contains_ticket(ticket)) {
            return Err(CoreError::InvalidArgument);
        }
        let Some(Tracked(knows)) = D::query_caller_event(event, Tracked(instance))? else {
            return Ok(false);
        };
        if ticket.is_none() || self.core.timelines().is_retired(ticket) {
            return Ok(true);
        }
        let ghost before = self.core;
        self.core.mark_timeline_complete(timeline, ticket.seq(), Tracked(knows));
        proof {
            lemma_core_transition_after_external_completion(&before, &self.core, timeline);
            Self::lemma_preserve_siblings(
                &before,
                &self.core,
                CoreFootprint::preserve_all(Some(timeline), None),
                self.host,
                &self.host_ctx,
                &self.device,
                &self.nvme,
                self.peers@,
            );
            assert(self.core.all_versions_bound()) by {
                reveal(FrameTable::same_directory);
            }
        }
        Ok(true)
    }

    /// Acquire a zero-copy local read lease on a specific published GPU-VRAM `frame`.
    /// Returns `Ok(None)` if `frame` is not currently `STATE_PUBLISHED`.
    pub fn acquire_lease_gpu_by_frame(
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
            final(self).host_spec() == old(self).host_spec(),
            final(self).device_spec() == old(self).device_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).peers_spec() == old(self).peers_spec(),
            final(self).core_spec().spec_spec() == old(self).core_spec().spec_spec(),
            final(shares).well_formed(),
            final(shares).id() == old(shares).id(),
            final(shares).node() == old(shares).node(),
            r matches Ok(Some(lease)) ==> {
                &&& lease.frame == frame
                &&& lease.handle.frame_spec() == frame
                &&& final(self).core_spec().active_lease_matches(lease.handle)
                &&& !final(self).core_spec().active_leases_spec()[lease.handle.slot_spec() as int]->Some_0.internal
                &&& lease.cap@.is_cooperative()
                &&& lease.cap@.instance_id() == final(self).core_spec().instance_id()
                &&& lease.cap@.loc() == final(self).core_spec().frames_spec().frame(frame).slot.loc
                &&& lease.cap@.share()
                    == final(self).core_spec().active_leases_spec()[lease.handle.slot_spec() as int]->Some_0.share@
                &&& read_admitted(lease.cap@.frontier(), final(self).core_spec().citations())
                &&& lease.cap@.frontier().readers.is_empty()
                &&& final(self).core_spec().frames_spec().returned_reads(
                    frame,
                    lease.cap@,
                    Ticket::NONE,
                    final(self).core_spec().kernel_view(),
                )
            },
    {
        hide(CacheCore::well_formed);
        let Some(device) = self.device.as_ref() else {
            return Err(CoreError::UnsupportedTier);
        };
        if !device.owns_device_frame(frame) {
            return Err(CoreError::InvalidArgument);
        }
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
                self.host,
                &self.host_ctx,
                &self.device,
                &self.nvme,
                self.peers@,
            );
            assert(self.core.all_versions_bound()) by {
                reveal(FrameTable::same_directory);
            }
            device.lemma_device_layout(&self.core);
        }
        let sync_point = device.frame_sync_point(frame);
        Ok(Some(GpuLease { handle, version, frame, sync_point, cap }))
    }

    /// Acquire a zero-copy local read lease on a specific published Host-DRAM `frame`.
    /// Returns `Ok(None)` if `frame` is not currently `STATE_PUBLISHED`.
    pub fn acquire_lease_host_by_frame(
        &mut self,
        Tracked(instance): Tracked<&TransferInstance>,
        Tracked(shares): Tracked<&mut ShareSource>,
        frame: FrameId,
    ) -> (r: BackendResult<Option<HostLease<'a>>>)
        requires
            old(self).well_formed(),
            instance.id() == old(self).core_spec().instance_id(),
            old(shares).well_formed(),
            old(shares).id() == old(self).core_spec().instance_id(),
            old(shares).node() == old(self).core_spec().node(),
        ensures
            final(self).well_formed(),
            final(self).host_spec() == old(self).host_spec(),
            final(self).device_spec() == old(self).device_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).peers_spec() == old(self).peers_spec(),
            final(self).core_spec().spec_spec() == old(self).core_spec().spec_spec(),
            final(shares).well_formed(),
            final(shares).id() == old(shares).id(),
            final(shares).node() == old(shares).node(),
            r matches Ok(Some(lease)) ==> {
                &&& lease.handle.frame_spec() == frame
                &&& final(self).core_spec().active_lease_matches(lease.handle)
                &&& !final(self).core_spec().active_leases_spec()[lease.handle.slot_spec() as int]->Some_0.internal
                &&& lease.cap@.is_cooperative()
                &&& lease.cap@.instance_id() == final(self).core_spec().instance_id()
                &&& lease.cap@.loc() == final(self).core_spec().frames_spec().frame(frame).slot.loc
                &&& lease.cap@.share()
                    == final(self).core_spec().active_leases_spec()[lease.handle.slot_spec() as int]->Some_0.share@
                &&& read_admitted(lease.cap@.frontier(), final(self).core_spec().citations())
                &&& lease.cap@.frontier().readers.is_empty()
                &&& final(self).core_spec().frames_spec().returned_reads(
                    frame,
                    lease.cap@,
                    Ticket::NONE,
                    final(self).core_spec().kernel_view(),
                )
            },
    {
        hide(CacheCore::well_formed);
        if !self.host.owns_frame(frame) {
            return Err(CoreError::InvalidArgument);
        }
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
                self.host,
                &self.host_ctx,
                &self.device,
                &self.nvme,
                self.peers@,
            );
            assert(self.core.all_versions_bound()) by {
                reveal(FrameTable::same_directory);
            }
            lemma_slab_frame_slot(
                &self.core,
                self.host.tier,
                self.host.first_frame,
                self.host.num_frames,
                self.host.buffer.space(),
                frame,
            );
        }
        let slice = self.host.frame_slice(frame);
        Ok(Some(HostLease { handle, version, slice, cap }))
    }
}

} // verus!
