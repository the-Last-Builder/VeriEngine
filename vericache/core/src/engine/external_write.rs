#![cfg_attr(verus_only, verifier::loop_isolation(false))]
//! Formally verified external Host/GPU write reservations, asynchronous parked
//! publication/abort on caller device streams, caller stream fence tickets,
//! `SealMode` conflict handling, and direct-by-frame local lease acquisition.
use super::boundary::{
    bind_caller_device_stream, can_bind_caller_device_stream, is_caller_device_timeline,
};
#[cfg(verus_only)]
use super::nvme_storage::{
    lemma_nvme_timeline_distinct_from_kind, lemma_preserve_nvme, nvme_timeline_distinct,
};
#[cfg(verus_only)]
use super::peer_storage::{
    lemma_peer_pulls_untouched_not_checked_out_sealing, lemma_peer_timeline_distinct_from_kind,
    lemma_preserve_peer_storage, peer_storage_timeline_distinct,
};
use super::{CacheEngine, GpuLease, HostLease, SealMode};
#[cfg(verus_only)]
use crate::backends::device::device_puts_untouched;
use crate::backends::device::{DeviceBackend, DeviceEvent, DeviceSlice, DeviceStream};
#[cfg(verus_only)]
use crate::backends::host::{lemma_core_transition_preserves_host, HostBackend};
#[cfg(all(feature = "rdma", verus_only))]
use crate::backends::rdma::peer::lemma_pending_pull_frame_is_sealing;
use crate::backends::BackendResult;
#[cfg(verus_only)]
use crate::backends::{
    core_transition, fenced_shares_preserved, lemma_core_transition_after_external_completion,
    lemma_core_transition_external_event, lemma_core_transition_no_event, lemma_core_wf_facts,
    lemma_slab_owns_tier_frame, source_fresh_for_ledger, CoreFootprint, VersionFootprint,
};
use crate::frame::*;
use crate::kernel::*;
use crate::provenance::PendingPutProof;
#[cfg(verus_only)]
use crate::provenance::{
    complete_receipts, event_succeeded, replica_survives_disjoint_writes, replica_valid,
    revoked_submap, KnowledgeLedger,
};
use crate::spec::*;
use crate::timeline::TimelineKind;
#[cfg(verus_only)]
use foundation::tracked::{closure_from, knowledge_of, EventInfo, Frontier};
use transfer_core::context::*;
use transfer_core::domain::SlotRef;
#[cfg(verus_only)]
use transfer_core::domain::{NodeId, TransferDomain, TransferEvent};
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

/// Outcome of committing/publishing a write under `SealMode`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SealOutcome {
    Published { frame: FrameId, version: VersionId },
    Duplicate { existing_frame: FrameId },
}

/// Exclusive reservation for a direct host-memory write into a sealing Host-DRAM frame.
///
/// The reservation holds the frame's exclusive `SlotToken` so the caller may write directly
/// to `host_addr` and either `commit_host_write` or `abort_host_write`.
#[must_use = "commit or abort the host reservation on its issuing engine"]
pub struct HostWriteReservation {
    pub(crate) core_id: Option<u64>,
    pub(crate) handle: WriteHandle,
    pub(crate) token: Tracked<SlotToken>,
    #[cfg_attr(not(verus_only), allow(dead_code))]
    pub(crate) version_name: Tracked<Option<VersionUnused>>,
    pub(crate) host_addr: usize,
    pub(crate) frame_size: usize,
}

impl HostWriteReservation {
    pub open(crate) spec fn handle_spec(&self) -> WriteHandle {
        self.handle
    }

    pub open(crate) spec fn host_addr_spec(&self) -> usize {
        self.host_addr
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

    /// Address of the reserved frame, pinned when the host slab is registered with a device.
    #[inline]
    pub fn host_addr(&self) -> (r: usize)
        ensures
            r == self.host_addr_spec(),
    {
        self.host_addr
    }

    #[inline]
    pub fn frame_size(&self) -> (r: usize)
        ensures
            r == self.frame_size_spec(),
    {
        self.frame_size
    }

    pub open(crate) spec fn issued_by<T: ByteTransport, D: DeviceBackend>(
        &self,
        engine: &CacheEngine<T, D>,
    ) -> bool {
        self.core_id == engine.core.runtime_id()
    }

    pub open(crate) spec fn valid_for<T: ByteTransport, D: DeviceBackend>(
        &self,
        engine: &CacheEngine<T, D>,
    ) -> bool {
        let c = engine.core;
        let f = self.handle.frame;
        let v = self.handle.version;
        &&& self.issued_by(engine)
        &&& exists|hi: int|
            0 <= hi < engine.hosts@.len() && (#[trigger] engine.hosts@[hi]).owns(f)
                && self.handle.tier == engine.hosts@[hi].tier_spec() && self.host_addr
                == engine.hosts@[hi].buffer.address() + (f.0 - engine.hosts@[hi].first_frame.0)
                * engine.hosts@[hi].buffer.slot_len()
        &&& f.0 < c.frames_spec().metas_spec().len()
        &&& c.frames_spec().meta(f).state == STATE_SEALING
        &&& !c.frames_spec().meta(f).queued()
        &&& !c.frames_spec().meta(f).reserved()
        &&& c.frames_spec().meta(f).token_checked_out()
        &&& !c.frames_spec().meta(f).overflow()
        &&& forall|j: int|
            0 <= j < 4 ==> c.timelines_spec().retired(
                #[trigger] c.frames_spec().meta(f).inline_read_tickets[j],
            )
        &&& c.frames_spec().frame(f).token is None
        &&& c.frames_spec().frame(f).slot == self.handle.slot@
        &&& c.frames_spec().frame(f).tier == self.handle.tier
        &&& c.frames_spec().frame(f).bound_key == Some(self.handle.key)
        &&& c.frames_spec().frame(f).bound_version == Some(v)
        &&& !c.frames_spec().versions_spec()@.contains_key(v)
        &&& v.origin_node == c.node_id_spec() && v.seq < c.next_version_seq_spec()
        &&& (c.has_version_registry() <==> self.version_name@ is Some)
        &&& (self.version_name@ matches Some(name) ==> {
            &&& name.instance_id() == cluster_version_instance_id()
            &&& name.element() == (v.origin_node as NodeId, v.seq)
        })
        &&& slot_is_owned(self.token@, c.instance_id(), self.handle.slot@.loc)
        &&& write_admitted(slot_frontier(self.token@), c.citations())
        &&& self.frame_size == c.frames_spec().tier_frame_size(self.handle.tier)
        &&& forall|d: int, i: int|
            0 <= d < engine.devices@.len() && 0 <= i < (
            #[trigger] engine.devices@[d]).pending_puts_spec().len() ==> !(
            #[trigger] engine.devices@[d].pending_puts_spec()[i]).publishes_new_version(v)
        &&& ({
            #[cfg(feature = "rdma")]
            let ok = forall|p: int, k: int|
                0 <= p < engine.peers@.len() && 0 <= k < (
                #[trigger] engine.peers@[p]).pending_pulls@.len() ==> (
                #[trigger] engine.peers@[p].pending_pulls@[k]).pull.handle.frame != f;
            #[cfg(not(feature = "rdma"))]
            let ok = true;
            ok
        })
    }
}

/// Exclusive reservation for an external direct write (e.g., an inference kernel)
/// into a sealing GPU VRAM frame.
#[must_use = "park or abort the GPU reservation on its issuing engine"]
pub struct GpuWriteReservation {
    pub(crate) core_id: Option<u64>,
    pub(crate) handle: WriteHandle,
    pub(crate) token: Tracked<SlotToken>,
    #[cfg_attr(not(verus_only), allow(dead_code))]
    pub(crate) version_name: Tracked<Option<VersionUnused>>,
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

    pub open(crate) spec fn issued_by<T: ByteTransport, D: DeviceBackend>(
        &self,
        engine: &CacheEngine<T, D>,
    ) -> bool {
        self.core_id == engine.core.runtime_id()
    }

    pub open(crate) spec fn valid_for<T: ByteTransport, D: DeviceBackend>(
        &self,
        engine: &CacheEngine<T, D>,
    ) -> bool {
        let c = engine.core;
        let f = self.handle.frame;
        let v = self.handle.version;
        &&& self.issued_by(engine)
        &&& exists|di: int|
            0 <= di < engine.devices@.len() && (#[trigger] engine.devices@[di]).owns_device(f)
                && self.handle.tier == engine.devices@[di].device_tier_spec()
        &&& f.0 < c.frames_spec().metas_spec().len()
        &&& c.frames_spec().meta(f).state == STATE_SEALING
        &&& !c.frames_spec().meta(f).queued()
        &&& !c.frames_spec().meta(f).reserved()
        &&& c.frames_spec().meta(f).token_checked_out()
        &&& !c.frames_spec().meta(f).overflow()
        &&& forall|j: int|
            0 <= j < 4 ==> c.timelines_spec().retired(
                #[trigger] c.frames_spec().meta(f).inline_read_tickets[j],
            )
        &&& c.frames_spec().frame(f).token is None
        &&& c.frames_spec().frame(f).slot == self.handle.slot@
        &&& c.frames_spec().frame(f).tier == self.handle.tier
        &&& c.frames_spec().frame(f).bound_key == Some(self.handle.key)
        &&& c.frames_spec().frame(f).bound_version == Some(v)
        &&& !c.frames_spec().versions_spec()@.contains_key(v)
        &&& v.origin_node == c.node_id_spec() && v.seq < c.next_version_seq_spec()
        &&& (c.has_version_registry() <==> self.version_name@ is Some)
        &&& (self.version_name@ matches Some(name) ==> {
            &&& name.instance_id() == cluster_version_instance_id()
            &&& name.element() == (v.origin_node as NodeId, v.seq)
        })
        &&& slot_is_owned(self.token@, c.instance_id(), self.handle.slot@.loc)
        &&& write_admitted(slot_frontier(self.token@), c.citations())
        &&& self.frame_size == c.frames_spec().tier_frame_size(self.handle.tier)
        &&& forall|d: int, i: int|
            0 <= d < engine.devices@.len() && 0 <= i < (
            #[trigger] engine.devices@[d]).pending_puts_spec().len() ==> !(
            #[trigger] engine.devices@[d].pending_puts_spec()[i]).publishes_new_version(v)
        &&& ({
            #[cfg(feature = "rdma")]
            let ok = forall|p: int, k: int|
                0 <= p < engine.peers@.len() && 0 <= k < (
                #[trigger] engine.peers@[p]).pending_pulls@.len() ==> (
                #[trigger] engine.peers@[p].pending_pulls@[k]).pull.handle.frame != f;
            #[cfg(not(feature = "rdma"))]
            let ok = true;
            ok
        })
    }
}

/// An asynchronous external GPU write parked in `CacheCore` (`STATE_SEALING`)
/// awaiting observation of its recorded hardware `event`.
#[must_use = "poll until Published, Duplicate, or Aborted to reclaim the frame and event"]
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
    pub(crate) version_name: Tracked<Option<VersionUnused>>,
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
    pub fn event(&self) -> &E {
        &self.event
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
    /// in flight; the frame will be discarded once hardware confirms the write event has retired.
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

    pub open(crate) spec fn issued_by<T: ByteTransport, D: DeviceBackend<Event = E>>(
        &self,
        engine: &CacheEngine<T, D>,
    ) -> bool {
        self.core_id == engine.core.runtime_id()
    }

    pub open(crate) spec fn valid_for<T: ByteTransport, D: DeviceBackend<Event = E>>(
        &self,
        engine: &CacheEngine<T, D>,
    ) -> bool {
        let c = engine.core;
        let f = self.frame;
        let v = self.version;
        let s = self.ticket.sequence();
        let cert = self.put_proof@.certificate;
        &&& self.issued_by(engine)
        &&& exists|di: int|
            0 <= di < engine.devices@.len() && (#[trigger] engine.devices@[di]).owns_device(f)
                && self.tier == engine.devices@[di].device_tier_spec()
        &&& forall|h: int|
            0 <= h < engine.hosts@.len() ==> self.timeline != (
            #[trigger] engine.hosts@[h]).timeline_spec()
        &&& forall|d: int|
            0 <= d < engine.devices@.len() ==> self.timeline != (
            #[trigger] engine.devices@[d]).timeline_id_spec()
        &&& nvme_timeline_distinct(&engine.nvme, self.timeline)
        &&& peer_storage_timeline_distinct(&engine.peers, self.timeline)
        &&& (self.timeline as int) < c.timelines_spec().kinds_spec().len()
        &&& !(c.timelines_spec().kinds_spec()[self.timeline as int] is Host)
        &&& !(c.timelines_spec().kinds_spec()[self.timeline as int] is IoUring)
        &&& !(c.timelines_spec().kinds_spec()[self.timeline as int] is RdmaQueuePair)
        &&& self.ticket != Ticket::NONE
        &&& self.ticket.timeline_id() == self.timeline
        &&& c.timelines_spec().issued(self.timeline, s)
        &&& f.0 < c.frames_spec().metas_spec().len()
        &&& c.frames_spec().meta(f).state == STATE_SEALING
        &&& !c.frames_spec().meta(f).queued()
        &&& !c.frames_spec().meta(f).reserved()
        &&& !c.frames_spec().meta(f).token_checked_out()
        &&& c.frames_spec().meta(f).last_write_ticket == self.ticket
        &&& c.frames_spec().frame(f).tier == self.tier
        &&& c.frames_spec().frame(f).slot == self.slot@
        &&& c.frames_spec().frame(f).bound_key == Some(self.key)
        &&& c.frames_spec().frame(f).bound_version == Some(v)
        &&& !c.frames_spec().versions_spec()@.contains_key(v)
        &&& v.origin_node == c.node_id_spec() && v.seq < c.next_version_seq_spec()
        &&& (c.has_version_registry() <==> self.version_name@ is Some)
        &&& (self.version_name@ matches Some(name) ==> {
            &&& name.instance_id() == cluster_version_instance_id()
            &&& name.element() == (v.origin_node as NodeId, v.seq)
        })
        &&& c.frames_spec().frame(f).token is Some
        &&& c.frames_spec().frame(f).frontier().last_writer == Some(cert.writer)
        &&& forall|d: int, i: int|
            0 <= d < engine.devices@.len() && 0 <= i < (
            #[trigger] engine.devices@[d]).pending_puts_spec().len() ==> !(
            #[trigger] engine.devices@[d].pending_puts_spec()[i]).publishes_new_version(v)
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

/// Outcome of non-blocking `CacheEngine::poll_external_gpu_write`.
pub enum ExternalWritePoll<E: DeviceEvent> {
    Pending(PendingExternalDeviceWrite<E>),
    Published { frame: FrameId, version: VersionId, event: E },
    Duplicate { frame: FrameId, existing_frame: FrameId, event: E },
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
        after.version_registry_enabled_spec() == before.version_registry_enabled_spec(),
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

impl<T: ByteTransport, D: DeviceBackend> CacheEngine<T, D> {
    pub(super) proof fn lemma_reserved_version_unbound(
        before: &Self,
        version: VersionId,
        tracked registry: &VersionRegistry,
        tracked pending: &Map<VersionId, VersionBinding>,
        tracked name: &VersionUnused,
    )
        requires
            before.well_formed(),
            before.core.version_registry_spec()@ == Some(*registry),
            before.pending_device_bindings@ == *pending,
            name.instance_id() == cluster_version_instance_id(),
            name.element() == (version.origin_node as NodeId, version.seq),
        ensures
            !before.core.frames_spec().versions_spec()@.contains_key(version),
            forall|d: int, i: int|
                0 <= d < before.devices@.len() && 0 <= i < (
                #[trigger] before.devices@[d]).pending_puts_spec().len() ==> !(
                #[trigger] before.devices@[d].pending_puts_spec()[i]).publishes_version(version),
    {
        assert(registry.instance.id() == cluster_version_instance_id()) by {
            reveal(CacheCore::well_formed);
        }
        if before.core.frames_spec().versions_spec()@.contains_key(version) {
            assert(before.core.has_version_binding(version)) by {
                assert(before.core.has_version_registry());
            }
            assert(registry.bindings.dom().contains(version));
            assert(registry.bindings[version].instance_id() == registry.instance.id()) by {
                reveal(CacheCore::well_formed);
            }
            registry.instance.unused_key_differs_from_binding(
                name,
                registry.bindings.tracked_borrow(version),
            );
        }
        if pending.contains_key(version) && pending[version].instance_id() == registry.instance.id()
            && pending[version].key() == name.element() {
            registry.instance.unused_key_differs_from_binding(
                name,
                pending.tracked_borrow(version),
            );
        }
        assert forall|d: int, i: int|
            0 <= d < before.devices@.len() && 0 <= i < (
            #[trigger] before.devices@[d]).pending_puts_spec().len() implies !(
        #[trigger] before.devices@[d].pending_puts_spec()[i]).publishes_version(version) by {
            let c = before.devices@[d];
            c.lemma_pending_put_model();
            c.lemma_pending_put_bindings(*pending);
            let puts = c.pending_puts_spec();
            if puts[i].publishes_version(version) {
                c.lemma_pending_put_valid(&before.core, i);
                assert(puts[i].binding_covered(*pending));
            }
        }
    }

    /// Reserve a ready Host-DRAM frame in `ArenaId::DEFAULT` for an external direct write.
    pub fn begin_host_write(&mut self, key: ObjectKey) -> (r: Result<
        HostWriteReservation,
        CoreError,
    >)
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
            final(self).core_spec().frames_spec().preserves_in_flight(
                &old(self).core_spec().frames_spec(),
                None,
            ),
            r matches Ok(res) ==> res.valid_for(final(self)) && res.handle_spec().key == key,
            r is Err ==> *final(self) == *old(self),
    {
        self.begin_host_write_in_arena(ArenaId::DEFAULT, key)
    }

    /// Reserve a ready Host-DRAM frame in `arena` for an external direct write.
    pub fn begin_host_write_in_arena(&mut self, arena: ArenaId, key: ObjectKey) -> (r: Result<
        HostWriteReservation,
        CoreError,
    >)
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
            final(self).core_spec().frames_spec().preserves_in_flight(
                &old(self).core_spec().frames_spec(),
                None,
            ),
            r matches Ok(res) ==> res.valid_for(final(self)) && res.handle_spec().key == key,
            r is Err ==> *final(self) == *old(self),
    {
        hide(CacheCore::well_formed);
        let Some(hi) = self.host_index_for_arena(arena) else {
            return Err(CoreError::UnsupportedTier);
        };
        proof {
            lemma_core_wf_facts(&self.core);
        }
        let host_tl = self.hosts[hi].timeline;
        let host_tier = self.hosts[hi].tier;
        if self.core.timelines().next_sequences()[host_tl as usize] > MAX_TICKET_SEQ {
            return Err(CoreError::SequenceExhausted);
        }
        let ghost before = self.core;
        let (handle, token) = self.core.begin_write(host_tier, key)?;
        let tracked version_name: Option<VersionUnused>;
        proof {
            Self::lemma_version_registry_enabled_iff(&self.core);
        }
        if self.core.version_registry_enabled() {
            proof {
                reveal(CacheCore::well_formed);
                version_name = Some(self.core.reserve_version_name(handle.version));
            }
        } else {
            proof {
                version_name = None;
            }
        }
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
                host_tier,
                self.hosts@[hi as int].first_frame,
                self.hosts@[hi as int].num_frames,
                self.hosts@[hi as int].buffer.space(),
                handle.frame,
            );
            if self.core.has_version_registry() {
                assert(self.core.all_versions_bound()) by {
                    reveal(FrameTable::same_directory);
                }
            }
            assert forall|d: int, i: int|
                0 <= d < self.devices@.len() && 0 <= i < (
                #[trigger] self.devices@[d]).pending_puts_spec().len() implies !(
            #[trigger] self.devices@[d].pending_puts_spec()[i]).publishes_new_version(
                handle.version,
            ) by {
                self.devices@[d].lemma_pending_put_valid(&before, i);
            }
            #[cfg(feature = "rdma")]
            {
                assert forall|p: int, k: int|
                    0 <= p < self.peers@.len() && 0 <= k < (
                    #[trigger] self.peers@[p]).pending_pulls@.len() implies (
                #[trigger] self.peers@[p].pending_pulls@[k]).pull.handle.frame != handle.frame by {
                    lemma_pending_pull_frame_is_sealing(&self.peers@[p], &before, k);
                }
            }
        }
        let slice = self.hosts[hi].frame_slice(handle.frame);
        Ok(
            HostWriteReservation {
                core_id: self.core.runtime_id(),
                handle,
                token,
                version_name: Tracked(version_name),
                host_addr: slice.addr(),
                frame_size: slice.len(),
            },
        )
    }

    /// Publish the bytes written directly to a reserved Host-DRAM frame (`SealMode::Replace`).
    pub fn commit_host_write(
        &mut self,
        Tracked(instance): Tracked<&TransferInstance>,
        reservation: HostWriteReservation,
    ) -> (r: Result<(VersionId, FrameId), CoreError>)
        requires
            old(self).well_formed(),
            instance.id() == old(self).core_spec().instance_id(),
            reservation.issued_by(old(self)) ==> reservation.valid_for(old(self)),
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).peers_spec() == old(self).peers_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            final(self).core_spec().frames_spec().preserves_in_flight(
                &old(self).core_spec().frames_spec(),
                Some(reservation.handle_spec().frame),
            ),
            r is Err ==> final(self).core_spec().spec_spec() == old(self).core_spec().spec_spec(),
    {
        match self.commit_host_write_with_mode(Tracked(instance), reservation, SealMode::Replace)? {
            SealOutcome::Published { frame, version } => Ok((version, frame)),
            SealOutcome::Duplicate { .. } => Err(CoreError::WouldConflict),
        }
    }

    /// Publish the bytes written directly to a reserved Host-DRAM frame using `mode`.
    pub fn commit_host_write_with_mode(
        &mut self,
        Tracked(instance): Tracked<&TransferInstance>,
        reservation: HostWriteReservation,
        mode: SealMode,
    ) -> (r: Result<SealOutcome, CoreError>)
        requires
            old(self).well_formed(),
            instance.id() == old(self).core_spec().instance_id(),
            reservation.issued_by(old(self)) ==> reservation.valid_for(old(self)),
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).peers_spec() == old(self).peers_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            final(self).core_spec().frames_spec().preserves_in_flight(
                &old(self).core_spec().frames_spec(),
                Some(reservation.handle_spec().frame),
            ),
            r matches Ok(SealOutcome::Published { frame, version }) ==> {
                let cert = final(self).core_spec().frames_spec().frame(frame).cert.unwrap();
                &&& frame == reservation.handle_spec().frame
                &&& version == reservation.handle_spec().version
                &&& final(self).core_spec().frames_spec().meta(frame).state == STATE_PUBLISHED
                &&& final(self).core_spec().frames_spec().frame(frame).cert is Some
                &&& ({
                    let after = *final(self);
                    after.core_spec().has_version_registry()
                        ==> after.core_spec().has_version_binding(version)
                })
            },
            r is Err ==> final(self).core_spec().spec_spec() == old(self).core_spec().spec_spec(),
            mode == SealMode::Replace ==> !(r matches Ok(SealOutcome::Duplicate { .. })),
    {
        hide(CacheCore::well_formed);
        if reservation.core_id != self.core.runtime_id() {
            return Err(CoreError::InvalidArgument);
        }
        let Some(hi) = self.host_index_for_frame(reservation.handle.frame) else {
            return Err(CoreError::InvalidArgument);
        };
        proof {
            lemma_core_wf_facts(&self.core);
        }
        let host_tl = self.hosts[hi].timeline;
        if self.core.timelines().next_sequences()[host_tl as usize] > MAX_TICKET_SEQ {
            self.abort_host_write(reservation);
            return Err(CoreError::SequenceExhausted);
        }
        let ghost before = *self;
        let handle = reservation.handle;
        let Tracked(mut tok) = reservation.token;
        let frame = handle.frame;
        let version = handle.version;
        let tracked version_name_opt = reservation.version_name.get();
        proof {
            if self.core.has_version_registry() {
                Self::lemma_reserved_version_unbound(
                    &before,
                    version,
                    self.core.borrow_version_registry().tracked_borrow(),
                    self.pending_device_bindings.borrow(),
                    version_name_opt.tracked_borrow(),
                );
            }
        }
        let (ticket, cert) = self.hosts[hi].write_and_certify_host_slot_with(
            &mut self.host_ctx,
            &mut self.core,
            Tracked(instance),
            frame,
            handle.slot,
            Tracked(&mut tok),
            None,
        );
        let ghost after_write = self.core;
        let outcome = match mode {
            SealMode::Replace => {
                self.core.finish_write(handle, Tracked(tok), ticket, cert);
                SealOutcome::Published { frame, version }
            },
            SealMode::InsertIfAbsent => {
                match self.core.finish_write_if_absent(handle, Tracked(tok), ticket, cert) {
                    Ok(()) => SealOutcome::Published { frame, version },
                    Err(existing_frame) => SealOutcome::Duplicate { existing_frame },
                }
            },
        };
        proof {
            Self::lemma_version_registry_enabled_iff(&self.core);
        }
        if self.core.version_registry_enabled() {
            proof {
                lemma_core_wf_facts(&self.core);
                assert(self.core.has_version_registry() == before.core.has_version_registry());
                assert(version_name_opt is Some);
                assert(self.core.version_registry_spec()@->Some_0.instance.id()
                    == cluster_version_instance_id()) by {
                    reveal(CacheCore::well_formed);
                }
                assert(self.core.frames_spec().versions_spec()@.contains_key(version));
            }
            let tracked binding =
                self.core.borrow_version_registry().tracked_borrow().instance.bind(
                (version.origin_node as NodeId, version.seq),
                cert@.bytes,
                version_name_opt.tracked_unwrap(),
            );
            self.core.register_version_binding(version, Tracked(binding));
        }
        proof {
            let source = before.host_ctx.source@.source();
            let fp = CoreFootprint::finish_write(host_tl, source, frame, version);
            let fp_post = CoreFootprint {
                touched_in_flight_frames: ISet::empty().insert(frame),
                versions: VersionFootprint::only(ISet::empty().insert(version)),
                ..CoreFootprint::preserve_all(None, None)
            };
            lemma_core_wf_facts(&before.core);
            lemma_core_wf_facts(&after_write);
            lemma_core_wf_facts(&self.core);
            lemma_core_frames_separated(&before.core);
            assert(core_transition(&after_write, &self.core, fp_post)) by {
                reveal(core_transition);
                reveal(FrameTable::same_directory);
                assert(self.core.frames_spec().same_layout(&after_write.frames_spec()));
                assert(self.core.frames_spec().preserves_fenced_leases(&after_write.frames_spec()));
                assert(self.core.frames_spec().preserves_in_flight(
                    &after_write.frames_spec(),
                    Some(frame),
                ));
                assert(fenced_shares_preserved(
                    &after_write,
                    &self.core,
                    fp_post.touched_fenced_shares,
                ));
                assert forall|v: VersionId| #[trigger]
                    self.core.frames_spec().versions_spec()@.contains_key(v)
                        && !after_write.frames_spec().versions_spec()@.contains_key(
                        v,
                    ) implies fp_post.versions.allows(&after_write, v) by {
                    assert(v == version);
                }
            }
            assert(core_transition(&before.core, &self.core, fp)) by {
                reveal(core_transition);
                reveal(FrameTable::same_layout);
                reveal(FrameTable::same_directory);
                reveal(FrameTable::preserves_in_flight);
                assert(self.core.frames_spec().same_layout(&before.core.frames_spec()));
                assert(self.core.frames_spec().preserves_fenced_leases(&before.core.frames_spec()));
                assert(self.core.frames_spec().preserves_in_flight(
                    &before.core.frames_spec(),
                    Some(frame),
                ));
                assert(fenced_shares_preserved(&before.core, &self.core, fp.touched_fenced_shares));
                assert(before.core.frames_spec().versions_spec()@.submap_of(
                    self.core.frames_spec().versions_spec()@,
                ));
                assert(self.core.timelines_spec() == after_write.timelines_spec());
                assert(self.core.ledger_spec() == after_write.ledger_spec());
                assert(self.core.active_leases_spec() == before.core.active_leases_spec());
                assert forall|t: TimelineId|
                    t < before.core.timelines_spec().count_spec() && !fp.touched_timelines.contains(
                        t,
                    ) implies {
                    &&& (#[trigger] self.core.timelines_spec().next_seq_spec()[t as int])
                        == before.core.timelines_spec().next_seq_spec()[t as int]
                    &&& self.core.timelines_spec().confirmed_seq_spec()[t as int]
                        == before.core.timelines_spec().confirmed_seq_spec()[t as int]
                } by {
                    assert(t != host_tl);
                    assert(after_write.timelines_spec().next_seq_spec()[t as int]
                        == before.core.timelines_spec().next_seq_spec()[t as int]);
                }
                assert forall|t: TimelineId, s: u64|
                    t < before.core.timelines_spec().count_spec() && !fp.touched_timelines.contains(
                        t,
                    ) && 1 <= s
                        < before.core.timelines_spec().next_seq_spec()[t as int] implies #[trigger] self.core.timelines_spec().events_spec()@[(
                t, s)] == before.core.timelines_spec().events_spec()@[(t, s)] by {
                    assert(t != host_tl);
                    assert(after_write.timelines_spec().next_seq_spec()[t as int]
                        == before.core.timelines_spec().next_seq_spec()[t as int]);
                    assert(after_write.timelines_spec().events_spec()@[(t, s)]
                        == before.core.timelines_spec().events_spec()@[(t, s)]);
                }
                assert(before.core.ledger_spec()@.submitted.map().submap_of(
                    self.core.ledger_spec()@.submitted.map(),
                ));
                assert(before.core.ledger_spec()@.knows.set().subset_of(
                    self.core.ledger_spec()@.knows.set(),
                ));
                assert(before.core.ledger_spec()@.succeeded.dom().subset_of(
                    self.core.ledger_spec()@.succeeded.dom(),
                ));
                assert forall|v: VersionId| #[trigger]
                    self.core.frames_spec().versions_spec()@.contains_key(v)
                        && !before.core.frames_spec().versions_spec()@.contains_key(
                        v,
                    ) implies fp.versions.allows(&before.core, v) by {
                    assert(v == version);
                }
                assert(revoked_submap(
                    before.core.ledger_spec()@.revoked,
                    self.core.ledger_spec()@.revoked,
                ));
                assert forall|e: TransferEvent| #[trigger]
                    self.core.ledger_spec()@.submitted.dom().contains(e)
                        && !before.core.ledger_spec()@.submitted.dom().contains(e) implies e.source
                    == source && forall|f: FrameId|
                    f != frame && f.0 < before.core.frames_spec().metas_spec().len()
                        && FrameTable::is_in_flight_state(
                        (#[trigger] before.core.frames_spec().meta(f)).state,
                    ) ==> !self.core.ledger_spec()@.submitted.map()[e].access.writes.contains(
                        before.core.frames_spec().frame(f).slot.loc,
                    ) by {
                    assert(e == cert@.writer);
                    assert forall|f: FrameId|
                        f != frame && f.0 < before.core.frames_spec().metas_spec().len()
                            && FrameTable::is_in_flight_state(
                            (#[trigger] before.core.frames_spec().meta(f)).state,
                        ) implies !self.core.ledger_spec()@.submitted.map()[cert@.writer].access.writes.contains(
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
            assert forall|h: int| 0 <= h < self.hosts@.len() implies (
            #[trigger] self.hosts@[h]).well_formed(&self.core) by {
                if h == hi as int {
                    lemma_core_transition_preserves_host(
                        &after_write,
                        &self.core,
                        fp_post,
                        &self.hosts@[h],
                    );
                } else {
                    lemma_core_transition_preserves_host(
                        &before.core,
                        &self.core,
                        fp,
                        &self.hosts@[h],
                    );
                }
            }
            assert forall|d: int| 0 <= d < self.devices@.len() implies (
            #[trigger] self.devices@[d]).well_formed(&self.core) by {
                let c = self.devices@[d];
                c.lemma_pending_put_model();
                assert(device_puts_untouched(c.pending_puts_spec(), &before.core, fp)) by {
                    let puts = c.pending_puts_spec();
                    assert forall|i: int| 0 <= i < puts.len() implies match (
                    #[trigger] puts[i]).publish {
                        Some(
                            crate::backends::device::PendingDevicePublication {
                                version: pv,
                                only_if_current: false,
                                ..
                            },
                        ) => !fp.versions.specific.unwrap().contains(pv),
                        _ => true,
                    } by {
                        if let Some(
                            crate::backends::device::PendingDevicePublication {
                                version: pv,
                                only_if_current: false,
                                ..
                            },
                        ) = puts[i].publish {
                            if pv == version {
                                assert(puts[i].publishes_new_version(version));
                                assert(false);
                            }
                        }
                    }
                }
                c.preserve_across_core_transition(&before.core, &self.core, fp);
            }
            lemma_preserve_nvme(&before.core, &self.core, fp, &self.nvme);
            lemma_preserve_peer_storage(&before.core, &self.core, fp, &self.peers);
            if self.core.has_version_registry() {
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
        }
        Ok(outcome)
    }

    /// Return an unpublished host frame to the ready queue.
    pub fn abort_host_write(&mut self, reservation: HostWriteReservation)
        requires
            old(self).well_formed(),
            reservation.issued_by(old(self)) ==> reservation.valid_for(old(self)),
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).peers_spec() == old(self).peers_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            final(self).core_spec().spec_spec() == old(self).core_spec().spec_spec(),
            final(self).core_spec().frames_spec().preserves_in_flight(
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
        let ghost fp = CoreFootprint {
            touched_in_flight_frames: ISet::empty().insert(frame),
            ..CoreFootprint::preserve_all(None, None)
        };
        proof {
            if self.core.has_version_registry() {
                Self::lemma_reserved_version_unbound(
                    &before,
                    reservation.handle.version,
                    self.core.borrow_version_registry().tracked_borrow(),
                    self.pending_device_bindings.borrow(),
                    reservation.version_name.borrow().tracked_borrow(),
                );
            }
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
    }

    /// Reserve a ready GPU VRAM frame in `ArenaId::DEFAULT` for an external direct write.
    pub fn begin_gpu_write(&mut self, key: ObjectKey) -> (r: Result<GpuWriteReservation, CoreError>)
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
            final(self).core_spec().frames_spec().preserves_in_flight(
                &old(self).core_spec().frames_spec(),
                None,
            ),
            r matches Ok(res) ==> res.valid_for(final(self)) && res.handle_spec().key == key,
            r is Err ==> *final(self) == *old(self),
    {
        self.begin_gpu_write_in_arena(ArenaId::DEFAULT, key)
    }

    /// Reserve a ready GPU VRAM frame in `arena` for an external direct write.
    pub fn begin_gpu_write_in_arena(&mut self, arena: ArenaId, key: ObjectKey) -> (r: Result<
        GpuWriteReservation,
        CoreError,
    >)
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
            final(self).core_spec().frames_spec().preserves_in_flight(
                &old(self).core_spec().frames_spec(),
                None,
            ),
            r matches Ok(res) ==> res.valid_for(final(self)) && res.handle_spec().key == key,
            r is Err ==> *final(self) == *old(self),
    {
        hide(CacheCore::well_formed);
        let Some(di) = self.device_index_for_arena(arena) else {
            return Err(CoreError::UnsupportedTier);
        };
        let gpu_tier = self.devices[di].device_tier_id();
        let ghost before = self.core;
        let (handle, token) = self.core.begin_write(gpu_tier, key)?;
        let tracked version_name: Option<VersionUnused>;
        proof {
            Self::lemma_version_registry_enabled_iff(&self.core);
        }
        if self.core.version_registry_enabled() {
            proof {
                reveal(CacheCore::well_formed);
                version_name = Some(self.core.reserve_version_name(handle.version));
            }
        } else {
            proof {
                version_name = None;
            }
        }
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
                handle.frame,
            );
            self.devices@[di as int].lemma_frame_ownership(handle.frame);
            if self.core.has_version_registry() {
                assert(self.core.all_versions_bound()) by {
                    reveal(FrameTable::same_directory);
                }
            }
            assert forall|d: int, i: int|
                0 <= d < self.devices@.len() && 0 <= i < (
                #[trigger] self.devices@[d]).pending_puts_spec().len() implies !(
            #[trigger] self.devices@[d].pending_puts_spec()[i]).publishes_new_version(
                handle.version,
            ) by {
                self.devices@[d].lemma_pending_put_valid(&before, i);
            }
            #[cfg(feature = "rdma")]
            {
                assert forall|p: int, k: int|
                    0 <= p < self.peers@.len() && 0 <= k < (
                    #[trigger] self.peers@[p]).pending_pulls@.len() implies (
                #[trigger] self.peers@[p].pending_pulls@[k]).pull.handle.frame != handle.frame by {
                    lemma_pending_pull_frame_is_sealing(&self.peers@[p], &before, k);
                }
            }
        }
        let Some(slice) = self.devices[di].device_frame_slice(handle.frame) else {
            proof {
                assert(false);
            }
            return Err(CoreError::UnsupportedTier);
        };
        Ok(
            GpuWriteReservation {
                core_id: self.core.runtime_id(),
                handle,
                token,
                version_name: Tracked(version_name),
                device_addr: slice.device_addr(),
                frame_size: slice.len(),
            },
        )
    }

    /// Return an unparked GPU frame directly to `ready_queue`.
    pub fn abort_gpu_write(&mut self, reservation: GpuWriteReservation)
        requires
            old(self).well_formed(),
            reservation.issued_by(old(self)) ==> reservation.valid_for(old(self)),
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).peers_spec() == old(self).peers_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            final(self).core_spec().spec_spec() == old(self).core_spec().spec_spec(),
            final(self).core_spec().frames_spec().preserves_in_flight(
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
        let ghost fp = CoreFootprint {
            touched_in_flight_frames: ISet::empty().insert(frame),
            ..CoreFootprint::preserve_all(None, None)
        };
        proof {
            if self.core.has_version_registry() {
                Self::lemma_reserved_version_unbound(
                    &before,
                    reservation.handle.version,
                    self.core.borrow_version_registry().tracked_borrow(),
                    self.pending_device_bindings.borrow(),
                    reservation.version_name.borrow().tracked_borrow(),
                );
            }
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
    }

    /// Park an asynchronous external GPU write on caller compute stream `stream`,
    /// recording `event` on `stream` so `poll_external_gpu_write` can observe completion
    /// without blocking.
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
            forall|d: int|
                0 <= d < old(self).devices_spec().len() ==> old(stream).source().source() != (
                #[trigger] old(self).devices_spec()[d]).event_source_spec(),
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
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).peers_spec() == old(self).peers_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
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
        let Some(di) = self.device_index_for_frame(reservation.handle.frame) else {
            return Err((CoreError::UnsupportedTier, reservation, event));
        };
        if !is_caller_device_timeline::<D>(&self.core, timeline, stream) {
            return Err((CoreError::InvalidArgument, reservation, event));
        }
        proof {
            lemma_core_wf_facts(&self.core);
        }
        let mut hi: usize = 0;
        while hi < self.hosts.len()
            invariant
                hi <= self.hosts@.len(),
                forall|k: int|
                    0 <= k < hi ==> (#[trigger] self.hosts@[k]).timeline_spec() != timeline,
            decreases self.hosts@.len() - hi,
        {
            if timeline == self.hosts[hi].timeline {
                return Err((CoreError::InvalidArgument, reservation, event));
            }
            hi += 1;
        }
        let mut dj: usize = 0;
        while dj < self.devices.len()
            invariant
                dj <= self.devices@.len(),
                forall|k: int|
                    0 <= k < dj ==> (#[trigger] self.devices@[k]).timeline_id_spec() != timeline,
            decreases self.devices@.len() - dj,
        {
            if timeline == self.devices[dj].timeline_id() || stream.runtime_id()
                == self.devices[dj].stream().runtime_id() {
                return Err((CoreError::InvalidArgument, reservation, event));
            }
            dj += 1;
        }
        if stream.device_id() != self.devices[di].device() || reservation.handle.tier.0
            != self.devices[di].device_tier_id().0 {
            return Err((CoreError::InvalidArgument, reservation, event));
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
            if self.core.has_version_registry() {
                Self::lemma_reserved_version_unbound(
                    &before,
                    version,
                    self.core.borrow_version_registry().tracked_borrow(),
                    self.pending_device_bindings.borrow(),
                    reservation.version_name.borrow().tracked_borrow(),
                );
            }
        }
        let tracked mut tok = reservation.token.get();
        let write_res = {
            proof {
                self.devices@[di as int].lemma_device_layout(&before.core);
                self.devices@[di as int].lemma_frame_ownership(frame);
                crate::backends::lemma_slab_frame_slot(
                    &before.core,
                    self.devices@[di as int].device_tier_spec(),
                    self.devices@[di as int].device_first_frame_spec(),
                    self.devices@[di as int].device_num_frames_spec(),
                    self.devices@[di as int].buffer_spec().reg_space(),
                    frame,
                );
                assert(slot.is_full());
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
            let Some(dst_slice) = self.devices[di].device_frame_slice(frame) else {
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
            assert(after_ticket_core.timelines_spec().ticket_covers(ticket, ev));
        }
        self.core.park_write(reservation.handle, Tracked(tok), ticket);
        proof {
            lemma_core_wf_facts(&self.core);
            lemma_core_frames_separated(&before.core);
            let ghost src = before_stream.source().source();
            let ghost fp = CoreFootprint {
                touched_in_flight_frames: ISet::empty().insert(frame),
                written_in_flight_frames: ISet::empty().insert(frame),
                ..CoreFootprint::preserve_all(Some(timeline), Some(src))
            };
            assert(core_transition(&before.core, &self.core, fp)) by {
                reveal(core_transition);
                reveal(FrameTable::same_layout);
                reveal(FrameTable::same_directory);
                reveal(FrameTable::preserves_in_flight);
                assert(self.core.frames_spec().same_layout(&before.core.frames_spec()));
                assert(self.core.frames_spec().preserves_fenced_leases(&before.core.frames_spec()));
                assert(self.core.frames_spec().preserves_in_flight(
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
                    f != frame && f.0 < before.core.frames_spec().metas_spec().len()
                        && FrameTable::is_in_flight_state(
                        (#[trigger] before.core.frames_spec().meta(f)).state,
                    ) ==> !self.core.ledger_spec()@.submitted.map()[e].access.writes.contains(
                        before.core.frames_spec().frame(f).slot.loc,
                    ) by {
                    assert(e == ev);
                    assert forall|f: FrameId|
                        f != frame && f.0 < before.core.frames_spec().metas_spec().len()
                            && FrameTable::is_in_flight_state(
                            (#[trigger] before.core.frames_spec().meta(f)).state,
                        ) implies !self.core.ledger_spec()@.submitted.map()[ev].access.writes.contains(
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
            lemma_nvme_timeline_distinct_from_kind(&self.nvme, &before.core, timeline);
            lemma_peer_timeline_distinct_from_kind(&self.peers, &before.core, timeline);
            assert forall|h: int| 0 <= h < self.hosts@.len() implies (
            #[trigger] self.hosts@[h]).ctx.source@.source() != src by {
                assert(self.hosts@[h].well_formed(&before.core));
            }
            assert forall|d: int| 0 <= d < self.devices@.len() implies (
            #[trigger] self.devices@[d]).event_source_spec() != src by {
                assert(self.devices@[d] == old(self).devices_spec()[d]);
            }
            Self::lemma_preserve_siblings(
                &before.core,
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

    /// Non-blocking poll of a parked external GPU write (`SealMode::Replace`).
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
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).peers_spec() == old(self).peers_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
    {
        self.poll_external_gpu_write_with_mode(pending, SealMode::Replace, Tracked(instance))
    }

    /// Non-blocking poll of a parked external GPU write with explicit `SealMode`.
    pub fn poll_external_gpu_write_with_mode(
        &mut self,
        pending: PendingExternalDeviceWrite<D::Event>,
        mode: SealMode,
        Tracked(instance): Tracked<&TransferInstance>,
    ) -> (r: Result<ExternalWritePoll<D::Event>, (CoreError, PendingExternalDeviceWrite<D::Event>)>)
        requires
            old(self).well_formed(),
            instance.id() == old(self).core_spec().instance_id(),
            pending.issued_by(old(self)) ==> pending.valid_for(old(self)),
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).peers_spec() == old(self).peers_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            match r {
                Err(_) => *final(self) == *old(self),
                Ok(ExternalWritePoll::Pending(_)) => *final(self) == *old(self),
                Ok(ExternalWritePoll::Published { frame, version, .. }) => {
                    &&& frame == pending.frame_spec()
                    &&& version == pending.version_spec()
                    &&& final(self).core_spec().frames_spec().meta(frame).state == STATE_PUBLISHED
                    &&& ({
                        let after = *final(self);
                        after.core_spec().has_version_registry()
                            ==> after.core_spec().has_version_binding(version)
                    })
                    &&& old(self).core_spec().spec_spec()@.versions_monotonic(
                        final(self).core_spec().spec_spec()@,
                    )
                },
                Ok(ExternalWritePoll::Duplicate { frame, .. }) => {
                    &&& frame == pending.frame_spec()
                    &&& final(self).core_spec().frames_spec().meta(frame).state == STATE_DRAINING
                },
                Ok(ExternalWritePoll::Aborted { frame, .. }) => {
                    &&& frame == pending.frame_spec()
                    &&& (final(self).core_spec().frames_spec().meta(frame).state == STATE_EMPTY
                        || final(self).core_spec().frames_spec().meta(frame).state
                        == STATE_DRAINING)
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
        let tracked version_name_opt = pending.version_name.get();

        proof {
            lemma_core_wf_facts(&self.core);
        }
        if !self.core.timelines().is_retired(ticket) {
            self.core.mark_timeline_complete(timeline, ticket.seq(), Tracked(knows));
            proof {
                lemma_core_transition_after_external_completion(&before.core, &self.core, timeline);
            }
        } else {
            proof {
                crate::backends::lemma_core_transition_refl(
                    &before.core,
                    CoreFootprint::preserve_all(Some(timeline), None),
                );
            }
        }
        let ghost after_obs = self.core;

        proof {
            lemma_core_wf_facts(&before.core);
            lemma_core_wf_facts(&after_obs);
            let w = put_proof.certificate.writer;
            assert(after_obs.timelines_spec().issued(timeline, ticket.sequence()));
            assert(after_obs.timelines_spec().retired(ticket));
            assert(after_obs.timelines_spec().events_spec()@.contains_key(
                (timeline, ticket.sequence()),
            )) by {
                reveal(CacheCore::well_formed);
            }
            assert(after_obs.timelines_spec().ticket_covers(ticket, w)) by {
                assert(after_obs.timelines_spec().events_spec()@[(timeline, ticket.sequence())]
                    == w);
            }
            assert(after_obs.citations().contains(w)) by {
                reveal(CacheCore::well_formed);
                let tl_tbl = after_obs.timelines_spec();
                let led = after_obs.ledger_spec()@;
                assert(tl_tbl.well_formed(after_obs.instance_id(), after_obs.node(), &led));
                assert(tl_tbl.events_spec()@[(timeline, ticket.sequence())] == w);
                assert(led.submitted.dom().contains(w));
                assert(1 <= ticket.sequence() <= tl_tbl.confirmed_seq_spec()[timeline as int]);
                assert(tl_tbl.observed(timeline, ticket.sequence(), after_obs.node(), led.knows));
                assert(led.knows.set().contains((after_obs.node(), w)));
            }
            assert(put_proof.observed(after_obs.ledger_spec()@, after_obs.node())) by {
                assert(put_proof.events == seq![w]);
            }
            put_proof.preserve(
                before.core.ledger_spec()@,
                after_obs.ledger_spec()@,
                after_obs.node(),
            );
        }

        if publish {
            self.finish_external_gpu_publish(
                Ghost(before),
                Ghost(after_obs),
                frame,
                version,
                timeline,
                ticket,
                event,
                mode,
                Ghost(put_proof),
                Tracked(version_name_opt),
            )
        } else {
            self.finish_external_gpu_abort(
                Ghost(before),
                Ghost(after_obs),
                frame,
                tier,
                timeline,
                ticket,
                event,
            )
        }
    }

    fn finish_external_gpu_publish(
        &mut self,
        Ghost(before): Ghost<Self>,
        Ghost(after_obs): Ghost<CacheCore>,
        frame: FrameId,
        version: VersionId,
        timeline: TimelineId,
        ticket: Ticket,
        event: D::Event,
        mode: SealMode,
        Ghost(put_proof): Ghost<PendingPutProof>,
        Tracked(version_name_opt): Tracked<Option<VersionUnused>>,
    ) -> (r: Result<ExternalWritePoll<D::Event>, (CoreError, PendingExternalDeviceWrite<D::Event>)>)
        requires
            before.well_formed(),
            old(self).core_spec() == after_obs,
            old(self).hosts_spec() == before.hosts_spec(),
            old(self).host_ctx_spec() == before.host_ctx_spec(),
            old(self).devices_spec() == before.devices_spec(),
            old(self).pending_device_bindings_spec() == before.pending_device_bindings_spec(),
            old(self).nvme_spec() == before.nvme_spec(),
            old(self).peers_spec() == before.peers_spec(),
            old(self).arenas_spec() == before.arenas_spec(),
            after_obs.well_formed(),
            core_transition(
                &before.core_spec(),
                &after_obs,
                CoreFootprint::preserve_all(Some(timeline), None),
            ),
            after_obs.frames_spec() == before.core_spec().frames_spec(),
            after_obs.catalog_spec() == before.core_spec().catalog_spec(),
            after_obs.spec_spec() == before.core_spec().spec_spec(),
            after_obs.version_registry_spec() == before.core_spec().version_registry_spec(),
            after_obs.timelines_spec().issued(ticket.timeline_id(), ticket.sequence()),
            after_obs.timelines_spec().retired(ticket),
            after_obs.timelines_spec().events_spec()@.contains_key((timeline, ticket.sequence())),
            after_obs.timelines_spec().events_spec()@[(timeline, ticket.sequence())]
                == put_proof.certificate.writer,
            after_obs.citations().contains(put_proof.certificate.writer),
            forall|h: int|
                0 <= h < before.hosts_spec().len() ==> timeline != (
                #[trigger] before.hosts_spec()[h]).timeline_spec(),
            forall|d: int|
                0 <= d < before.devices_spec().len() ==> timeline != (
                #[trigger] before.devices_spec()[d]).timeline_id_spec(),
            nvme_timeline_distinct(&before.nvme_spec(), timeline),
            peer_storage_timeline_distinct(&before.peers_spec(), timeline),
            ticket != Ticket::NONE && ticket.timeline_id() == timeline,
            frame.0 < after_obs.frames_spec().metas_spec().len(),
            after_obs.frames_spec().meta(frame).state == STATE_SEALING,
            !after_obs.frames_spec().meta(frame).queued(),
            !after_obs.frames_spec().meta(frame).reserved(),
            !after_obs.frames_spec().meta(frame).token_checked_out(),
            after_obs.frames_spec().meta(frame).last_write_ticket == ticket,
            after_obs.frames_spec().frame(frame).bound_version == Some(version),
            after_obs.frames_spec().frame(frame).bound_key is Some,
            !after_obs.frames_spec().versions_spec()@.contains_key(version),
            version.origin_node != after_obs.node_id_spec() || version.seq
                < after_obs.next_version_seq_spec() || version.seq
                >= after_obs.version_seq_limit_spec(),
            after_obs.frames_spec().frame(frame).slot == put_proof.certificate.slot,
            after_obs.frames_spec().frame(frame).token is Some,
            after_obs.frames_spec().frame(frame).frontier().last_writer == Some(
                put_proof.certificate.writer,
            ),
            (before.core_spec().has_version_registry() <==> version_name_opt is Some),
            version_name_opt matches Some(name) ==> {
                &&& name.instance_id() == cluster_version_instance_id()
                &&& name.element() == (version.origin_node as NodeId, version.seq)
            },
            forall|d: int, i: int|
                0 <= d < before.devices_spec().len() && 0 <= i < (
                #[trigger] before.devices_spec()[d]).pending_puts_spec().len() ==> !(
                #[trigger] before.devices_spec()[d].pending_puts_spec()[i]).publishes_new_version(
                    version,
                ),
            put_proof.pending(after_obs.ledger_spec()@, after_obs.node()),
            put_proof.observed(after_obs.ledger_spec()@, after_obs.node()),
            put_proof.certificate.bytes.len() == put_proof.certificate.slot.slot_len,
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == before.hosts_spec(),
            final(self).devices_spec() == before.devices_spec(),
            final(self).nvme_spec() == before.nvme_spec(),
            final(self).peers_spec() == before.peers_spec(),
            final(self).arenas_spec() == before.arenas_spec(),
            match r {
                Ok(ExternalWritePoll::Published { frame: rf, version: rv, .. }) => {
                    &&& rf == frame
                    &&& rv == version
                    &&& final(self).core_spec().frames_spec().meta(rf).state == STATE_PUBLISHED
                    &&& (final(self).core_spec().has_version_registry()
                        ==> final(self).core_spec().has_version_binding(rv))
                    &&& before.core_spec().spec_spec()@.versions_monotonic(
                        final(self).core_spec().spec_spec()@,
                    )
                },
                Ok(ExternalWritePoll::Duplicate { frame: rf, .. }) => {
                    &&& rf == frame
                    &&& final(self).core_spec().frames_spec().meta(rf).state == STATE_DRAINING
                },
                _ => false,
            },
    {
        hide(CacheCore::well_formed);
        hide(replica_valid);
        hide(complete_receipts);
        let ghost cert;
        proof {
            lemma_core_wf_facts(&before.core);
            lemma_core_wf_facts(&after_obs);
            cert = put_proof.certify(after_obs.ledger_spec()@, after_obs.node());
            assert(after_obs.frames_spec().frame(frame).completed_writes(cert));
        }
        let out = match mode {
            SealMode::Replace => {
                self.core.publish_parked_write(frame, ticket, Ghost(cert));
                ExternalWritePoll::Published { frame, version, event }
            },
            SealMode::InsertIfAbsent => {
                match self.core.publish_parked_write_if_absent(frame, ticket, Ghost(cert)) {
                    Ok(()) => ExternalWritePoll::Published { frame, version, event },
                    Err(existing_frame) => {
                        ExternalWritePoll::Duplicate { frame, existing_frame, event }
                    },
                }
            },
        };
        proof {
            Self::lemma_version_registry_enabled_iff(&self.core);
        }
        if self.core.version_registry_enabled() {
            proof {
                lemma_core_wf_facts(&self.core);
                assert(self.core.has_version_registry() == before.core.has_version_registry());
                assert(version_name_opt is Some);
                assert(self.core.version_registry_spec()@->Some_0.instance.id()
                    == cluster_version_instance_id()) by {
                    reveal(CacheCore::well_formed);
                }
                assert(self.core.frames_spec().versions_spec()@.contains_key(version));
            }
            let tracked binding =
                self.core.borrow_version_registry().tracked_borrow().instance.bind(
                (version.origin_node as NodeId, version.seq),
                cert.bytes,
                version_name_opt.tracked_unwrap(),
            );
            self.core.register_version_binding(version, Tracked(binding));
        }
        proof {
            lemma_core_wf_facts(&self.core);
            let fp = CoreFootprint::completion(
                timeline,
                ISet::empty().insert(frame),
                ISet::empty(),
                VersionFootprint::only(ISet::empty().insert(version)),
            );
            assert(core_transition(&before.core, &self.core, fp)) by {
                reveal(core_transition);
                assert(self.core.frames_spec().same_layout(&before.core.frames_spec()));
                assert(self.core.frames_spec().preserves_fenced_leases(&before.core.frames_spec()));
                assert(self.core.frames_spec().preserves_in_flight(
                    &before.core.frames_spec(),
                    Some(frame),
                ));
                assert(fenced_shares_preserved(&before.core, &self.core, fp.touched_fenced_shares));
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
            assert forall|d: int| 0 <= d < self.devices@.len() implies device_puts_untouched(
                (#[trigger] self.devices@[d]).pending_puts_spec(),
                &before.core,
                fp,
            ) by {
                let c = self.devices@[d];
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
                assert forall|i: int| 0 <= i < puts.len() implies match (
                #[trigger] puts[i]).publish {
                    Some(
                        crate::backends::device::PendingDevicePublication {
                            version: pv,
                            only_if_current: false,
                            ..
                        },
                    ) => !fp.versions.specific.unwrap().contains(pv),
                    _ => true,
                } by {
                    if let Some(
                        crate::backends::device::PendingDevicePublication {
                            version: pv,
                            only_if_current: false,
                            ..
                        },
                    ) = puts[i].publish {
                        if pv == version {
                            assert(puts[i].publishes_new_version(version));
                            assert(false);
                        }
                    }
                }
            }
            lemma_peer_pulls_untouched_not_checked_out_sealing(&self.peers, &before.core, fp);
            Self::lemma_preserve_siblings(
                &before.core,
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
        }
        Ok(out)
    }

    fn finish_external_gpu_abort(
        &mut self,
        Ghost(before): Ghost<Self>,
        Ghost(after_obs): Ghost<CacheCore>,
        frame: FrameId,
        tier: TierId,
        timeline: TimelineId,
        ticket: Ticket,
        event: D::Event,
    ) -> (r: Result<ExternalWritePoll<D::Event>, (CoreError, PendingExternalDeviceWrite<D::Event>)>)
        requires
            before.well_formed(),
            old(self).core_spec() == after_obs,
            old(self).hosts_spec() == before.hosts_spec(),
            old(self).host_ctx_spec() == before.host_ctx_spec(),
            old(self).devices_spec() == before.devices_spec(),
            old(self).pending_device_bindings_spec() == before.pending_device_bindings_spec(),
            old(self).nvme_spec() == before.nvme_spec(),
            old(self).peers_spec() == before.peers_spec(),
            old(self).arenas_spec() == before.arenas_spec(),
            after_obs.well_formed(),
            core_transition(
                &before.core_spec(),
                &after_obs,
                CoreFootprint::preserve_all(Some(timeline), None),
            ),
            after_obs.frames_spec() == before.core_spec().frames_spec(),
            after_obs.catalog_spec() == before.core_spec().catalog_spec(),
            after_obs.spec_spec() == before.core_spec().spec_spec(),
            after_obs.version_registry_spec() == before.core_spec().version_registry_spec(),
            after_obs.timelines_spec().valid_ticket(ticket),
            after_obs.timelines_spec().retired(ticket),
            forall|h: int|
                0 <= h < before.hosts_spec().len() ==> timeline != (
                #[trigger] before.hosts_spec()[h]).timeline_spec(),
            forall|d: int|
                0 <= d < before.devices_spec().len() ==> timeline != (
                #[trigger] before.devices_spec()[d]).timeline_id_spec(),
            nvme_timeline_distinct(&before.nvme_spec(), timeline),
            peer_storage_timeline_distinct(&before.peers_spec(), timeline),
            ticket != Ticket::NONE && ticket.timeline_id() == timeline,
            frame.0 < after_obs.frames_spec().metas_spec().len(),
            after_obs.frames_spec().meta(frame).state == STATE_SEALING,
            !after_obs.frames_spec().meta(frame).queued(),
            !after_obs.frames_spec().meta(frame).reserved(),
            !after_obs.frames_spec().meta(frame).token_checked_out(),
            after_obs.frames_spec().meta(frame).last_write_ticket == ticket,
            after_obs.frames_spec().frame(frame).tier == tier,
            after_obs.frames_spec().frame(frame).token is Some,
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == before.hosts_spec(),
            final(self).devices_spec() == before.devices_spec(),
            final(self).nvme_spec() == before.nvme_spec(),
            final(self).peers_spec() == before.peers_spec(),
            final(self).arenas_spec() == before.arenas_spec(),
            r matches Ok(ExternalWritePoll::Aborted { frame: rf, .. }) && rf == frame && (
            final(self).core_spec().frames_spec().meta(rf).state == STATE_EMPTY
                || final(self).core_spec().frames_spec().meta(rf).state == STATE_DRAINING)
                && final(self).core_spec().spec_spec() == before.core_spec().spec_spec(),
    {
        hide(CacheCore::well_formed);
        hide(replica_valid);
        hide(complete_receipts);
        let free_res = self.core.free_in_flight_parked(frame, tier, ticket);
        proof {
            match free_res {
                Ok(true) => {
                    assert(self.core.frames_spec().meta(frame).state == STATE_EMPTY);
                },
                Ok(false) => {
                    assert(self.core.frames_spec().meta(frame).state == STATE_DRAINING);
                },
                Err(_) => {
                    assert(false);
                },
            }
            lemma_core_wf_facts(&before.core);
            lemma_core_wf_facts(&self.core);
            let fp = CoreFootprint::completion(
                timeline,
                ISet::empty().insert(frame),
                ISet::empty(),
                VersionFootprint::unchanged(),
            );
            assert(core_transition(&before.core, &self.core, fp)) by {
                reveal(core_transition);
                reveal(FrameTable::same_layout);
                reveal(FrameTable::same_directory);
                reveal(FrameTable::preserves_in_flight);
                assert(self.core.frames_spec().same_layout(&before.core.frames_spec()));
                assert(self.core.frames_spec().preserves_fenced_leases(&before.core.frames_spec()));
                assert(self.core.frames_spec().preserves_in_flight(
                    &before.core.frames_spec(),
                    Some(frame),
                ));
                assert(fenced_shares_preserved(&before.core, &self.core, fp.touched_fenced_shares));
            }
            assert forall|d: int| 0 <= d < self.devices@.len() implies device_puts_untouched(
                (#[trigger] self.devices@[d]).pending_puts_spec(),
                &before.core,
                fp,
            ) by {
                let c = self.devices@[d];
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
            }
            lemma_peer_pulls_untouched_not_checked_out_sealing(&self.peers, &before.core, fp);
            Self::lemma_preserve_siblings(
                &before.core,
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
        Ok(ExternalWritePoll::Aborted { frame, event })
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
            forall|d: int|
                0 <= d < old(self).devices_spec().len() ==> old(stream).source().source() != (
                #[trigger] old(self).devices_spec()[d]).event_source_spec(),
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
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).peers_spec() == old(self).peers_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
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
        let mut hi: usize = 0;
        while hi < self.hosts.len()
            invariant
                hi <= self.hosts@.len(),
                forall|k: int|
                    0 <= k < hi ==> (#[trigger] self.hosts@[k]).timeline_spec() != timeline,
            decreases self.hosts@.len() - hi,
        {
            if timeline == self.hosts[hi].timeline {
                return Err(CoreError::InvalidArgument);
            }
            hi += 1;
        }
        let mut di: usize = 0;
        while di < self.devices.len()
            invariant
                di <= self.devices@.len(),
                forall|k: int|
                    0 <= k < di ==> (#[trigger] self.devices@[k]).timeline_id_spec() != timeline,
            decreases self.devices@.len() - di,
        {
            if timeline == self.devices[di].timeline_id() || stream.runtime_id()
                == self.devices[di].stream().runtime_id() {
                return Err(CoreError::InvalidArgument);
            }
            di += 1;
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
            lemma_nvme_timeline_distinct_from_kind(&self.nvme, &before, timeline);
            lemma_peer_timeline_distinct_from_kind(&self.peers, &before, timeline);
            assert forall|h: int| 0 <= h < self.hosts@.len() implies (
            #[trigger] self.hosts@[h]).ctx.source@.source() != ev.source by {
                assert(self.hosts@[h].well_formed(&before));
            }
            assert forall|d: int| 0 <= d < self.devices@.len() implies (
            #[trigger] self.devices@[d]).event_source_spec() != ev.source by {
                assert(self.devices@[d] == old(self).devices_spec()[d]);
            }
            Self::lemma_preserve_siblings(
                &before,
                &self.core,
                CoreFootprint::preserve_all(Some(timeline), Some(ev.source)),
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
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).peers_spec() == old(self).peers_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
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
        let mut hi: usize = 0;
        while hi < self.hosts.len()
            invariant
                hi <= self.hosts@.len(),
                forall|k: int|
                    0 <= k < hi ==> (#[trigger] self.hosts@[k]).timeline_spec() != timeline,
            decreases self.hosts@.len() - hi,
        {
            if timeline == self.hosts[hi].timeline {
                return Err(CoreError::InvalidArgument);
            }
            hi += 1;
        }
        let mut di: usize = 0;
        while di < self.devices.len()
            invariant
                di <= self.devices@.len(),
                forall|k: int|
                    0 <= k < di ==> (#[trigger] self.devices@[k]).timeline_id_spec() != timeline,
            decreases self.devices@.len() - di,
        {
            if timeline == self.devices[di].timeline_id() {
                return Err(CoreError::InvalidArgument);
            }
            di += 1;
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
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).peers_spec() == old(self).peers_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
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
        let Some(di) = self.device_index_for_frame(frame) else {
            return Err(CoreError::InvalidArgument);
        };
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
            self.devices@[di as int].lemma_device_layout(&self.core);
        }
        let sync_point = self.devices[di].frame_sync_point(frame);
        Ok(Some(GpuLease { handle, version, frame, sync_point, cap }))
    }

    /// Acquire a zero-copy local read lease on a specific published Host-DRAM `frame`.
    /// Returns `Ok(None)` if `frame` is not currently `STATE_PUBLISHED`.
    pub fn acquire_lease_host_by_frame(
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
        let Some(hi) = self.host_index_for_frame(frame) else {
            return Err(CoreError::InvalidArgument);
        };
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
        Ok(
            Some(
                HostLease { handle, version, arena, slot_index, host_addr, frame_size, slice, cap },
            ),
        )
    }

    /// Promote an idle `STATE_MUTABLE` Host-DRAM frame into a `HostWriteReservation`
    /// ready for `commit_host_write_with_mode` (`SealMode::Replace` or `InsertIfAbsent`).
    pub fn promote_mut_to_host_write(&mut self, frame: FrameId, key: ObjectKey) -> (r: Result<
        HostWriteReservation,
        CoreError,
    >)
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
            r matches Ok(res) ==> res.valid_for(final(self)) && res.handle_spec().frame == frame
                && res.handle_spec().key == key,
            r is Err ==> *final(self) == *old(self),
    {
        hide(CacheCore::well_formed);
        let Some(hi) = self.host_index_for_frame(frame) else {
            return Err(CoreError::UnsupportedTier);
        };
        proof {
            lemma_core_wf_facts(&self.core);
            crate::backends::lemma_slab_frame_slot(
                &self.core,
                self.hosts@[hi as int].tier,
                self.hosts@[hi as int].first_frame,
                self.hosts@[hi as int].num_frames,
                self.hosts@[hi as int].buffer.space(),
                frame,
            );
        }
        let host_tl = self.hosts[hi].timeline;
        let host_tier = self.hosts[hi].tier;
        if self.core.timelines().next_sequences()[host_tl as usize] > MAX_TICKET_SEQ {
            return Err(CoreError::SequenceExhausted);
        }
        if !self.core.can_allocate_version() {
            return Err(CoreError::SequenceExhausted);
        }
        let Some(meta) = self.core.frame_meta(frame) else {
            return Err(CoreError::InvalidArgument);
        };
        if meta.state != STATE_MUTABLE || (meta.flags & FLAG_IN_READY_QUEUE) != 0 || (meta.flags
            & FLAG_RESERVED) != 0 || (meta.flags & FLAG_TOKEN_CHECKED_OUT) != 0
            || meta.active_local_reads != 0 || (meta.flags & FLAG_READ_OVERFLOW) != 0
            || !self.core.timelines().is_retired(meta.last_write_ticket)
            || !self.core.timelines().is_retired(meta.inline_read_tickets[0])
            || !self.core.timelines().is_retired(meta.inline_read_tickets[1])
            || !self.core.timelines().is_retired(meta.inline_read_tickets[2])
            || !self.core.timelines().is_retired(meta.inline_read_tickets[3]) {
            return Err(CoreError::WouldConflict);
        }
        let ghost before = self.core;
        let ghost slot = self.core.frames_spec().frame(frame).slot;
        proof {
            assert(before.frames_spec().meta(frame).active_fenced_leases == 0
                && before.frames_spec().frame(frame).token is Some) by {
                reveal(CacheCore::well_formed);
                assert(before.frames_spec().valid_frame(frame, before.kernel_view()));
            }
            Self::lemma_parked_frame_write_admitted(&before, frame, before.citations(), None);
        }
        let version = self.core.freeze_to_sealing(frame, key, Ticket::NONE).unwrap();
        let token = self.core.checkout_in_flight_token(frame).unwrap();
        proof {
            assert(Some(token@) == before.frames_spec().frame(frame).token);
            assert(token@ == before.frames_spec().frame(frame).token->Some_0);
        }
        let tracked version_name: Option<VersionUnused>;
        proof {
            Self::lemma_version_registry_enabled_iff(&self.core);
        }
        if self.core.version_registry_enabled() {
            proof {
                assert(before.version_registry_spec()@->Some_0.source.min_seq()
                    <= before.next_version_seq_spec() as nat) by {
                    reveal(CacheCore::well_formed);
                }
                version_name = Some(self.core.reserve_version_name(version));
            }
        } else {
            proof {
                version_name = None;
            }
        }
        let handle = WriteHandle { frame, tier: host_tier, key, version, slot: Ghost(slot) };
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
                            super::nvme_storage::lemma_nvme_op_valid_facts(
                                &self.nvme@[n],
                                &before,
                                k,
                            );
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
            assert(slot_is_owned(token@, self.core.instance_id(), slot.loc)) by {
                reveal(CacheCore::well_formed);
            }
            assert(!self.core.frames_spec().versions_spec()@.contains_key(version)) by {
                reveal(CacheCore::well_formed);
                reveal(FrameTable::same_directory);
            }
            assert forall|d: int, i: int|
                0 <= d < self.devices@.len() && 0 <= i < (
                #[trigger] self.devices@[d]).pending_puts_spec().len() implies !(
            #[trigger] self.devices@[d].pending_puts_spec()[i]).publishes_new_version(version) by {
                self.devices@[d].lemma_pending_put_valid(&before, i);
            }
            #[cfg(feature = "rdma")]
            {
                assert forall|p: int, k: int|
                    0 <= p < self.peers@.len() && 0 <= k < (
                    #[trigger] self.peers@[p]).pending_pulls@.len() implies (
                #[trigger] self.peers@[p].pending_pulls@[k]).pull.handle.frame != frame by {
                    lemma_pending_pull_frame_is_sealing(&self.peers@[p], &before, k);
                }
            }
        }
        let slice = self.hosts[hi].frame_slice(frame);
        Ok(
            HostWriteReservation {
                core_id: self.core.runtime_id(),
                handle,
                token,
                version_name: Tracked(version_name),
                host_addr: slice.addr(),
                frame_size: slice.len(),
            },
        )
    }

    /// Asynchronously freeze and park an external GPU write directly from a `STATE_MUTABLE`
    /// GPU frame on caller compute `stream`. Permits unretired `record_mut_access` watermarks
    /// already ordered on `timeline` (zero CPU stall in AOT decode/prefill pipelines).
    /// On error, leaves `frame` untouched in `STATE_MUTABLE` and returns `event`.
    pub fn park_mut_gpu_write(
        &mut self,
        frame: FrameId,
        key: ObjectKey,
        stream: &mut D::Stream,
        timeline: TimelineId,
        mut event: D::Event,
        publish: bool,
        Tracked(instance): Tracked<&TransferInstance>,
    ) -> (r: Result<PendingExternalDeviceWrite<D::Event>, (CoreError, D::Event)>)
        requires
            old(self).well_formed(),
            instance.id() == old(self).core_spec().instance_id(),
            old(stream).well_formed(),
            old(stream).source().id() == instance.id(),
            old(stream).source().node() == old(self).core_spec().node(),
            old(stream).source_kind_valid(),
            forall|d: int|
                0 <= d < old(self).devices_spec().len() ==> old(stream).source().source() != (
                #[trigger] old(self).devices_spec()[d]).event_source_spec(),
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
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).peers_spec() == old(self).peers_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            final(self).core_spec().spec_spec() == old(self).core_spec().spec_spec(),
            match r {
                Err(_) => *final(stream) == *old(stream),
                Ok(pending) => {
                    &&& pending.valid_for(final(self))
                    &&& pending.frame_spec() == frame
                    &&& pending.key_spec() == key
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
        let Some(di) = self.device_index_for_frame(frame) else {
            return Err((CoreError::UnsupportedTier, event));
        };
        if !is_caller_device_timeline::<D>(&self.core, timeline, stream) {
            return Err((CoreError::InvalidArgument, event));
        }
        proof {
            lemma_core_wf_facts(&self.core);
        }
        let mut hi: usize = 0;
        while hi < self.hosts.len()
            invariant
                hi <= self.hosts@.len(),
                forall|k: int|
                    0 <= k < hi ==> (#[trigger] self.hosts@[k]).timeline_spec() != timeline,
            decreases self.hosts@.len() - hi,
        {
            if timeline == self.hosts[hi].timeline {
                return Err((CoreError::InvalidArgument, event));
            }
            hi += 1;
        }
        let mut dj: usize = 0;
        while dj < self.devices.len()
            invariant
                dj <= self.devices@.len(),
                forall|k: int|
                    0 <= k < dj ==> (#[trigger] self.devices@[k]).timeline_id_spec() != timeline,
            decreases self.devices@.len() - dj,
        {
            if timeline == self.devices[dj].timeline_id() || stream.runtime_id()
                == self.devices[dj].stream().runtime_id() {
                return Err((CoreError::InvalidArgument, event));
            }
            dj += 1;
        }
        if stream.device_id() != self.devices[di].device() {
            return Err((CoreError::InvalidArgument, event));
        }
        let next_seq = self.core.timelines().next_sequences()[timeline as usize];
        if next_seq > MAX_TICKET_SEQ {
            return Err((CoreError::SequenceExhausted, event));
        }
        if !can_bind_caller_device_stream(&self.caller_device_streams, timeline, stream) {
            return Err((CoreError::InvalidArgument, event));
        }
        if !self.core.can_allocate_version() {
            return Err((CoreError::SequenceExhausted, event));
        }
        let Some(meta) = self.core.frame_meta(frame) else {
            return Err((CoreError::InvalidArgument, event));
        };
        let mut tickets_ok = (meta.flags & FLAG_READ_OVERFLOW) == 0;
        let lw_ok = self.core.timelines().is_retired(meta.last_write_ticket) || (next_seq > 1
            && !meta.last_write_ticket.is_none() && meta.last_write_ticket.timeline() == timeline
            && meta.last_write_ticket.seq() <= next_seq - 1);
        if !lw_ok {
            tickets_ok = false;
        }
        let mut tj: usize = 0;
        while tj < 4
            invariant
                tj <= 4,
                tickets_ok ==> !meta.overflow() && lw_ok && forall|j: int|
                    0 <= j < tj ==> {
                        let k = #[trigger] meta.inline_read_tickets[j];
                        self.core.timelines_spec().retired(k) || (next_seq > 1 && k != Ticket::NONE
                            && k.timeline_id() == timeline && k.sequence() <= (next_seq - 1) as u64)
                    },
            decreases 4 - tj,
        {
            let k = meta.inline_read_tickets[tj];
            let k_ok = self.core.timelines().is_retired(k) || (next_seq > 1 && !k.is_none()
                && k.timeline() == timeline && k.seq() <= next_seq - 1);
            if !k_ok {
                tickets_ok = false;
            }
            tj += 1;
        }
        if meta.state != STATE_MUTABLE || (meta.flags & FLAG_IN_READY_QUEUE) != 0 || (meta.flags
            & FLAG_RESERVED) != 0 || (meta.flags & FLAG_TOKEN_CHECKED_OUT) != 0
            || meta.active_local_reads != 0 || !tickets_ok {
            return Err((CoreError::WouldConflict, event));
        }
        self.park_mut_gpu_write_checked(
            di,
            frame,
            key,
            meta.last_write_ticket,
            next_seq,
            stream,
            timeline,
            event,
            publish,
            Tracked(instance),
        )
    }

    fn park_mut_gpu_write_checked(
        &mut self,
        di: usize,
        frame: FrameId,
        key: ObjectKey,
        old_lw: Ticket,
        next_seq: u64,
        stream: &mut D::Stream,
        timeline: TimelineId,
        mut event: D::Event,
        publish: bool,
        Tracked(instance): Tracked<&TransferInstance>,
    ) -> (r: Result<PendingExternalDeviceWrite<D::Event>, (CoreError, D::Event)>)
        requires
            old(self).well_formed(),
            di < old(self).devices_spec().len(),
            old(self).devices_spec()[di as int].owns_device(frame),
            frame.0 < old(self).core_spec().frames_spec().metas_spec().len(),
            old(self).core_spec().frames_spec().meta(frame).state == STATE_MUTABLE,
            !old(self).core_spec().frames_spec().meta(frame).queued(),
            !old(self).core_spec().frames_spec().meta(frame).reserved(),
            !old(self).core_spec().frames_spec().meta(frame).token_checked_out(),
            old(self).core_spec().frames_spec().meta(frame).active_local_reads == 0,
            !old(self).core_spec().frames_spec().meta(frame).overflow(),
            old(self).core_spec().frames_spec().meta(frame).last_write_ticket == old_lw,
            old(self).core_spec().next_version_seq_spec() < old(
                self,
            ).core_spec().version_seq_limit_spec(),
            instance.id() == old(self).core_spec().instance_id(),
            old(stream).well_formed(),
            old(stream).device_spec() == old(self).devices_spec()[di as int].device_spec(),
            old(stream).source().id() == instance.id(),
            old(stream).source().node() == old(self).core_spec().node(),
            old(stream).source_kind_valid(),
            (timeline as usize) < old(self).core_spec().timelines_spec().count_spec(),
            (timeline as usize) < old(self).core_spec().timelines_spec().kinds_spec().len(),
            old(self).core_spec().timelines_spec().kinds_spec()[timeline as int] == old(
                stream,
            ).timeline_kind_spec(),
            !(old(stream).timeline_kind_spec() is Host),
            !(old(stream).timeline_kind_spec() is IoUring),
            !(old(stream).timeline_kind_spec() is RdmaQueuePair),
            next_seq == old(self).core_spec().timelines_spec().next_seq_spec()[timeline as int],
            next_seq <= MAX_TICKET_SEQ,
            forall|h: int|
                0 <= h < old(self).hosts_spec().len() ==> (#[trigger] old(
                    self,
                ).hosts_spec()[h]).timeline_spec() != timeline,
            forall|d: int|
                0 <= d < old(self).devices_spec().len() ==> {
                    &&& (#[trigger] old(self).devices_spec()[d]).timeline_id_spec() != timeline
                    &&& old(stream).source().source() != old(
                        self,
                    ).devices_spec()[d].event_source_spec()
                },
            source_fresh_for_ledger(old(stream).source(), old(self).core_spec().ledger_spec()@),
            old(stream).infos().map().submap_of(
                old(self).core_spec().ledger_spec()@.submitted.map(),
            ),
            old(stream).tail().subset_of(old(stream).infos().dom()),
            next_seq > 1 ==> old(self).core_spec().timelines_spec().prefix_in(
                timeline,
                (next_seq - 1) as u64,
                closure_from(old(stream).infos().map(), old(stream).tail()),
            ),
            old(self).core_spec().timelines_spec().retired(old_lw) || (next_seq > 1 && old_lw
                != Ticket::NONE && old_lw.timeline_id() == timeline && old_lw.sequence() <= (
            next_seq - 1) as u64),
            forall|j: int|
                0 <= j < 4 ==> {
                    let k = #[trigger] old(self).core_spec().frames_spec().meta(
                        frame,
                    ).inline_read_tickets[j];
                    old(self).core_spec().timelines_spec().retired(k) || (next_seq > 1 && k
                        != Ticket::NONE && k.timeline_id() == timeline && k.sequence() <= (next_seq
                        - 1) as u64)
                },
            event.well_formed(),
            event.device_spec() == old(stream).device_spec(),
            event.observer_spec() == old(self).core_spec().node(),
            event.infos_spec().instance_id() == instance.id(),
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).peers_spec() == old(self).peers_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            final(self).core_spec().spec_spec() == old(self).core_spec().spec_spec(),
            match r {
                Err(_) => *final(stream) == *old(stream),
                Ok(pending) => {
                    &&& pending.valid_for(final(self))
                    &&& pending.frame_spec() == frame
                    &&& pending.key_spec() == key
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
        let tier = self.devices[di].device_tier_id();
        let ghost before = *self;
        let ghost before_stream = *stream;
        let ghost before_ledger = self.core.ledger_spec()@;
        let ghost cited = self.core.citations();
        let ghost slot = self.core.frames_spec().frame(frame).slot;
        proof {
            lemma_core_wf_facts(&before.core);
        }
        let Tracked(mut tok) = self.core.checkout_in_flight_token(frame).unwrap();
        let ghost after_co_core = self.core;
        let write_res = {
            proof {
                self.devices@[di as int].lemma_device_layout(&before.core);
                self.devices@[di as int].lemma_frame_ownership(frame);
                crate::backends::lemma_slab_frame_slot(
                    &before.core,
                    self.devices@[di as int].device_tier_spec(),
                    self.devices@[di as int].device_first_frame_spec(),
                    self.devices@[di as int].device_num_frames_spec(),
                    self.devices@[di as int].buffer_spec().reg_space(),
                    frame,
                );
                assert(slot.is_full());
                let merged = stream.infos().map().union_prefer_right(
                    before.core.ledger_spec()@.submitted.map(),
                );
                assert(merged =~= before.core.ledger_spec()@.submitted.map());
                let waits = stream.tail().union(cited);
                let allowed = closure_from(merged, waits);
                assert(waits.subset_of(merged.dom()));
                assert(cited.subset_of(allowed)) by {
                    assert forall|x: TransferEvent| #[trigger]
                        cited.contains(x) implies allowed.contains(x) by {
                        assert(waits.contains(x));
                    }
                }
                let tl_opt = if next_seq > 1 {
                    Some((timeline, (next_seq - 1) as u64))
                } else {
                    None
                };
                if next_seq > 1 {
                    assert(closure_from(stream.infos().map(), stream.tail()).subset_of(allowed))
                        by {
                        assert forall|x: TransferEvent| #[trigger]
                            closure_from(stream.infos().map(), stream.tail()).contains(
                                x,
                            ) implies allowed.contains(x) by {
                            if stream.tail().contains(x) {
                                assert(waits.contains(x));
                            } else {
                                let m = choose|m: TransferEvent|
                                    stream.tail().contains(m) && (
                                    #[trigger] stream.infos().map()[m]).preds.contains(x);
                                assert(waits.contains(m));
                                assert(merged.contains_key(m));
                                assert(merged[m] == stream.infos().map()[m]);
                            }
                        }
                    }
                    assert(before.core.timelines_spec().prefix_in(
                        timeline,
                        (next_seq - 1) as u64,
                        allowed,
                    )) by {
                        assert forall|s: u64|
                            1 <= s <= (next_seq - 1) as u64 implies allowed.contains(
                            #[trigger] before.core.timelines_spec().events_spec()@[(timeline, s)],
                        ) by {
                            assert(closure_from(stream.infos().map(), stream.tail()).contains(
                                before.core.timelines_spec().events_spec()@[(timeline, s)],
                            ));
                        }
                    }
                }
                assert(before.core.frames_spec().meta(frame).active_fenced_leases == 0) by {
                    reveal(CacheCore::well_formed);
                    assert(before.core.frames_spec().valid_frame(frame, before.core.kernel_view()));
                }
                Self::lemma_parked_frame_write_admitted(&before.core, frame, allowed, tl_opt);
                assert(Some(tok) == before.core.frames_spec().frame(frame).token);
                assert(tok == before.core.frames_spec().frame(frame).token->Some_0);
                assert(write_admitted(slot_frontier(tok), allowed));
            }
            let Some(dst_slice) = self.devices[di].device_frame_slice(frame) else {
                proof {
                    assert(false);
                }
                return Err((CoreError::UnsupportedTier, event));
            };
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
                    assert(self.core == after_co_core);
                    Self::lemma_park_mut_gpu_rollback_pre(
                        &before.core,
                        &self.core,
                        frame,
                        old_lw,
                        tok,
                    );
                }
                self.core.park_in_flight_write(frame, Tracked(tok), old_lw);
                proof {
                    Self::lemma_park_mut_gpu_rollback_post(
                        &before.core,
                        &self.core,
                        frame,
                        &self.hosts,
                        &self.host_ctx,
                        &self.devices,
                        &self.nvme,
                        &self.peers,
                    );
                }
                return Err((e, event));
            },
        };
        let _ = bind_caller_device_stream(&mut self.caller_device_streams, timeline, stream);

        proof {
            lemma_core_wf_same_submitted_map(&after_co_core, &self.core);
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
            assert(after_co_core.disjoint_from_published(receipt.value().access.writes)) by {
                assert(receipt.value().access.writes =~= ISet::empty().insert(slot.loc));
                lemma_core_frames_separated(&before.core);
                assert forall|f: FrameId|
                    f.0 < after_co_core.frames_spec().metas_spec().len() && (
                    #[trigger] after_co_core.frames_spec().meta(f)).state
                        == STATE_PUBLISHED implies !receipt.value().access.writes.contains(
                    after_co_core.frames_spec().frame(f).slot.loc,
                ) by {
                    assert(f != frame);
                    assert(after_co_core.frames_spec().frame(f).slot
                        == before.core.frames_spec().frame(f).slot) by {
                        reveal(FrameTable::same_layout);
                    }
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
        let version = self.core.freeze_to_sealing(frame, key, Ticket::NONE).unwrap();
        let tracked version_name: Option<VersionUnused>;
        proof {
            Self::lemma_version_registry_enabled_iff(&self.core);
        }
        if self.core.version_registry_enabled() {
            proof {
                assert(after_ticket_core.version_registry_spec()@->Some_0.source.min_seq()
                    <= after_ticket_core.next_version_seq_spec() as nat) by {
                    reveal(CacheCore::well_formed);
                }
                version_name = Some(self.core.reserve_version_name(version));
            }
        } else {
            proof {
                version_name = None;
            }
        }
        let ghost put_proof;
        proof {
            lemma_core_wf_facts(&after_ticket_core);
            lemma_core_wf_facts(&self.core);
            assert(self.core.ledger_spec()@ == after_ticket_core.ledger_spec()@);
            assert(self.core.ledger_spec()@.submitted.dom()
                =~= before_ledger.submitted.dom().insert(ev));
            put_proof =
            PendingPutProof::direct_write(
                before_ledger,
                self.core.ledger_spec()@,
                self.core.node(),
                ev,
                slot,
                bytes,
            );
            assert(self.core.timelines_spec().ticket_covers(ticket, ev));
        }
        self.core.park_in_flight_write(frame, Tracked(tok), ticket);
        proof {
            Self::lemma_park_mut_gpu_post(
                &before.core,
                &self.core,
                frame,
                version,
                timeline,
                ticket,
                ev,
                slot,
                before_stream,
                *stream,
                before_ledger,
                cited,
                receipt.value(),
                &self.hosts,
                &self.host_ctx,
                &self.devices,
                &self.nvme,
                &self.peers,
            );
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
                version_name: Tracked(version_name),
                publish,
            },
        )
    }

    proof fn lemma_park_mut_gpu_rollback_pre(
        before_core: &CacheCore,
        co_core: &CacheCore,
        frame: FrameId,
        old_lw: Ticket,
        tok: SlotToken,
    )
        requires
            before_core.well_formed(),
            co_core.well_formed(),
            frame.0 < before_core.frames_spec().metas_spec().len(),
            before_core.frames_spec().meta(frame).state == STATE_MUTABLE,
            before_core.frames_spec().meta(frame).last_write_ticket == old_lw,
            before_core.frames_spec().meta(frame).active_local_reads == 0,
            before_core.frames_spec().frame(frame).token == Some(tok),
            co_core.node_id_spec() == before_core.node_id_spec(),
            co_core.timelines_spec() == before_core.timelines_spec(),
            co_core.ledger_spec() == before_core.ledger_spec(),
            co_core.frames_spec().meta(frame).overflow() == before_core.frames_spec().meta(
                frame,
            ).overflow(),
            co_core.frames_spec().meta(frame).inline_read_tickets == before_core.frames_spec().meta(
                frame,
            ).inline_read_tickets,
            co_core.frames_spec().ovf(frame) == before_core.frames_spec().ovf(frame),
            co_core.frames_spec().frame(frame).slot == before_core.frames_spec().frame(frame).slot,
        ensures
            co_core.timelines_spec().valid_ticket(old_lw),
            slot_is_owned(tok, co_core.instance_id(), co_core.frames_spec().frame(frame).slot.loc),
            forall|r: TransferEvent| #[trigger]
                slot_frontier(tok).readers.contains(r) ==> co_core.frames_spec().meta(
                    frame,
                ).accounts(
                    co_core.frames_spec().ovf(frame),
                    &co_core.timelines_spec(),
                    co_core.node(),
                    &co_core.ledger_spec()@,
                    r,
                ),
            slot_frontier(tok).last_writer matches Some(w) ==> co_core.citations().contains(w)
                || co_core.timelines_spec().ticket_covers(old_lw, w),
    {
        reveal(CacheCore::well_formed);
        assert(before_core.frames_spec().valid_frame(frame, before_core.kernel_view()));
        assert(before_core.frames_spec().meta(frame).ticket(4) == old_lw);
    }

    proof fn lemma_park_mut_gpu_rollback_post(
        before_core: &CacheCore,
        after_core: &CacheCore,
        frame: FrameId,
        hosts: &Vec<HostBackend>,
        host_ctx: &SyncContext,
        devices: &Vec<D>,
        nvme: &super::nvme_storage::NvmeStorage,
        peers: &super::peer_storage::PeerStorage<T>,
    )
        requires
            before_core.well_formed(),
            after_core.well_formed(),
            frame.0 < before_core.frames_spec().metas_spec().len(),
            before_core.frames_spec().meta(frame).state == STATE_MUTABLE,
            !before_core.frames_spec().meta(frame).token_checked_out(),
            before_core.frames_spec().frame(frame).token is Some,
            after_core.node_id_spec() == before_core.node_id_spec(),
            after_core.instance_id() == before_core.instance_id(),
            after_core.tiers_spec() == before_core.tiers_spec(),
            after_core.timelines_spec() == before_core.timelines_spec(),
            after_core.ledger_spec() == before_core.ledger_spec(),
            after_core.spec_spec() == before_core.spec_spec(),
            after_core.version_registry_spec() == before_core.version_registry_spec(),
            after_core.next_version_seq_spec() == before_core.next_version_seq_spec(),
            after_core.version_seq_limit_spec() == before_core.version_seq_limit_spec(),
            after_core.active_leases_spec() == before_core.active_leases_spec(),
            after_core.frames_spec().same_directory(&before_core.frames_spec()),
            after_core.frames_spec().preserves_in_flight(&before_core.frames_spec(), Some(frame)),
            after_core.frames_spec().preserves_fenced_leases(&before_core.frames_spec()),
            before_core.has_version_registry() ==> before_core.all_versions_bound(),
            super::hosts_well_formed(hosts@, host_ctx, before_core),
            host_ctx.ready(before_core.instance_id(), before_core.node()),
            source_fresh_for_ledger(host_ctx.source@, before_core.ledger_spec()@),
            forall|d: int|
                0 <= d < devices@.len() ==> (#[trigger] devices@[d]).well_formed(before_core),
            super::nvme_storage::nvme_compatible(nvme, before_core, hosts@, devices@),
            super::peer_storage::peer_storage_well_formed(
                peers,
                before_core,
                hosts@,
                devices@,
                nvme,
            ),
        ensures
            after_core.frames_spec().tier_frame_sizes_spec()
                == before_core.frames_spec().tier_frame_sizes_spec(),
            host_ctx.ready(after_core.instance_id(), after_core.node()),
            source_fresh_for_ledger(host_ctx.source@, after_core.ledger_spec()@),
            super::hosts_well_formed(hosts@, host_ctx, after_core),
            forall|d: int|
                0 <= d < devices@.len() ==> (#[trigger] devices@[d]).well_formed(after_core),
            super::nvme_storage::nvme_compatible(nvme, after_core, hosts@, devices@),
            super::peer_storage::peer_storage_well_formed(
                peers,
                after_core,
                hosts@,
                devices@,
                nvme,
            ),
            after_core.has_version_registry() ==> after_core.all_versions_bound(),
    {
        hide(CacheCore::well_formed);
        hide(replica_valid);
        hide(complete_receipts);
        lemma_core_wf_facts(before_core);
        lemma_core_wf_facts(after_core);
        let fp = CoreFootprint {
            touched_in_flight_frames: ISet::empty().insert(frame),
            ..CoreFootprint::preserve_all(None, None)
        };
        assert(core_transition(before_core, after_core, fp)) by {
            reveal(core_transition);
            reveal(FrameTable::same_layout);
            reveal(FrameTable::same_directory);
            reveal(FrameTable::preserves_in_flight);
        }
        assert forall|d: int| 0 <= d < devices@.len() implies device_puts_untouched(
            (#[trigger] devices@[d]).pending_puts_spec(),
            before_core,
            fp,
        ) by {
            let c = devices@[d];
            c.lemma_pending_put_model();
            let puts = c.pending_puts_spec();
            assert forall|i: int| 0 <= i < puts.len() implies (#[trigger] puts[i]).frame
                != frame by {
                c.lemma_pending_put_valid(before_core, i);
            }
        }
        #[cfg(feature = "nvme")]
        {
            assert forall|n: int| 0 <= n < nvme@.len() implies (
            #[trigger] nvme@[n]).pending_untouched(before_core, fp) by {
                let pending = nvme@[n].pending_transfers_spec();
                assert forall|k: int| 0 <= k < pending.len() implies ((
                #[trigger] pending[k]) matches Some(op) ==> !fp.touched_in_flight_frames.contains(
                    op.hop.dst_frame,
                )) by {
                    if pending[k].is_some() {
                        super::nvme_storage::lemma_nvme_op_valid_facts(&nvme@[n], before_core, k);
                    }
                }
            }
        }
        lemma_peer_pulls_untouched_not_checked_out_sealing(peers, before_core, fp);
        Self::lemma_preserve_siblings(
            before_core,
            after_core,
            fp,
            hosts,
            host_ctx,
            devices,
            nvme,
            peers,
        );
        if after_core.has_version_registry() {
            assert(after_core.all_versions_bound()) by {
                reveal(FrameTable::same_directory);
            }
        }
    }

    proof fn lemma_park_mut_gpu_post(
        before_core: &CacheCore,
        after_core: &CacheCore,
        frame: FrameId,
        version: VersionId,
        timeline: TimelineId,
        ticket: Ticket,
        ev: TransferEvent,
        slot: SlotRef,
        before_stream: D::Stream,
        after_stream: D::Stream,
        before_ledger: KnowledgeLedger,
        cited: ISet<TransferEvent>,
        ev_info: foundation::tracked::EventInfo<TransferDomain>,
        hosts: &Vec<HostBackend>,
        host_ctx: &SyncContext,
        devices: &Vec<D>,
        nvme: &super::nvme_storage::NvmeStorage,
        peers: &super::peer_storage::PeerStorage<T>,
    )
        requires
            before_core.well_formed(),
            after_core.well_formed(),
            before_ledger == before_core.ledger_spec()@,
            cited == before_core.citations(),
            frame.0 < before_core.frames_spec().metas_spec().len(),
            before_core.frames_spec().meta(frame).state == STATE_MUTABLE,
            !before_core.frames_spec().meta(frame).token_checked_out(),
            before_core.frames_spec().frame(frame).token is Some,
            before_core.frames_spec().frame(frame).slot == slot,
            after_core.node_id_spec() == before_core.node_id_spec(),
            after_core.instance_id() == before_core.instance_id(),
            after_core.tiers_spec() == before_core.tiers_spec(),
            after_core.spec_spec() == before_core.spec_spec(),
            after_core.has_version_registry() == before_core.has_version_registry(),
            after_core.has_version_registry()
                ==> after_core.version_registry_spec()@->Some_0.bindings
                == before_core.version_registry_spec()@->Some_0.bindings,
            after_core.next_version_seq_spec() == before_core.next_version_seq_spec() + 1,
            after_core.version_seq_limit_spec() == before_core.version_seq_limit_spec(),
            version == (VersionId {
                origin_node: before_core.node_id_spec(),
                seq: before_core.next_version_seq_spec(),
            }),
            after_core.frames_spec().same_directory(&before_core.frames_spec()),
            after_core.frames_spec().preserves_in_flight(&before_core.frames_spec(), Some(frame)),
            after_core.frames_spec().preserves_fenced_leases(&before_core.frames_spec()),
            after_core.active_leases_spec() == before_core.active_leases_spec(),
            after_core.timelines_spec().count_spec() == before_core.timelines_spec().count_spec(),
            after_core.timelines_spec().kinds_spec() == before_core.timelines_spec().kinds_spec(),
            after_core.timelines_spec().confirmed_seq_spec()
                == before_core.timelines_spec().confirmed_seq_spec(),
            timeline < before_core.timelines_spec().count_spec(),
            !(before_core.timelines_spec().kinds_spec()[timeline as int] is Host),
            !(before_core.timelines_spec().kinds_spec()[timeline as int] is IoUring),
            !(before_core.timelines_spec().kinds_spec()[timeline as int] is RdmaQueuePair),
            ticket != Ticket::NONE,
            ticket.timeline_id() == timeline,
            ticket.sequence() == before_core.timelines_spec().next_seq_spec()[timeline as int],
            after_core.timelines_spec().next_seq_spec()@
                == before_core.timelines_spec().next_seq_spec()@.update(
                timeline as int,
                (ticket.sequence() + 1) as u64,
            ),
            after_core.timelines_spec().events_spec()@
                == before_core.timelines_spec().events_spec()@.insert(
                (timeline, ticket.sequence()),
                ev,
            ),
            after_core.ledger_spec()@.submitted.map() == before_ledger.submitted.map().insert(
                ev,
                ev_info,
            ),
            !before_ledger.submitted.dom().contains(ev),
            after_core.ledger_spec()@.knows == before_ledger.knows,
            after_core.ledger_spec()@.succeeded == before_ledger.succeeded,
            after_core.ledger_spec()@.revoked == before_ledger.revoked,
            ev.source == before_stream.source().source(),
            ev_info.access.writes == ISet::empty().insert(slot.loc),
            before_stream.well_formed(),
            before_stream.source_kind_valid(),
            before_stream.infos().map().submap_of(before_ledger.submitted.map()),
            before_stream.tail().subset_of(before_stream.infos().dom()),
            after_stream.infos().map() == IMap::empty().insert(ev, ev_info),
            after_stream.tail() == ISet::empty().insert(ev),
            ev_info.preds == closure_from(
                before_stream.infos().map().union_prefer_right(before_ledger.submitted.map()),
                before_stream.tail().union(cited),
            ),
            before_core.timelines_spec().next_seq_spec()[timeline as int] > 1
                ==> before_core.timelines_spec().prefix_in(
                timeline,
                (before_core.timelines_spec().next_seq_spec()[timeline as int] - 1) as u64,
                closure_from(before_stream.infos().map(), before_stream.tail()),
            ),
            before_core.has_version_registry() ==> before_core.all_versions_bound(),
            super::hosts_well_formed(hosts@, host_ctx, before_core),
            host_ctx.ready(before_core.instance_id(), before_core.node()),
            source_fresh_for_ledger(host_ctx.source@, before_core.ledger_spec()@),
            host_ctx.source@.source().is_host(),
            forall|h: int|
                0 <= h < hosts@.len() ==> (#[trigger] hosts@[h]).timeline_spec() != timeline,
            forall|d: int|
                0 <= d < devices@.len() ==> {
                    &&& (#[trigger] devices@[d]).well_formed(before_core)
                    &&& devices@[d].timeline_id_spec() != timeline
                    &&& devices@[d].event_source_spec() != before_stream.source().source()
                },
            super::nvme_storage::nvme_compatible(nvme, before_core, hosts@, devices@),
            super::peer_storage::peer_storage_well_formed(
                peers,
                before_core,
                hosts@,
                devices@,
                nvme,
            ),
        ensures
            after_core.frames_spec().tier_frame_sizes_spec()
                == before_core.frames_spec().tier_frame_sizes_spec(),
            host_ctx.ready(after_core.instance_id(), after_core.node()),
            source_fresh_for_ledger(host_ctx.source@, after_core.ledger_spec()@),
            super::hosts_well_formed(hosts@, host_ctx, after_core),
            forall|d: int|
                0 <= d < devices@.len() ==> (#[trigger] devices@[d]).well_formed(after_core),
            super::nvme_storage::nvme_compatible(nvme, after_core, hosts@, devices@),
            super::peer_storage::peer_storage_well_formed(
                peers,
                after_core,
                hosts@,
                devices@,
                nvme,
            ),
            after_core.has_version_registry() ==> after_core.all_versions_bound(),
            !after_core.frames_spec().versions_spec()@.contains_key(version),
            nvme_timeline_distinct(nvme, timeline),
            peer_storage_timeline_distinct(peers, timeline),
            forall|d: int, i: int|
                0 <= d < devices@.len() && 0 <= i < (
                #[trigger] devices@[d]).pending_puts_spec().len() ==> !(
                #[trigger] devices@[d].pending_puts_spec()[i]).publishes_new_version(version),
            after_core.timelines_spec().prefix_in(
                timeline,
                ticket.sequence(),
                closure_from(after_stream.infos().map(), after_stream.tail()),
            ),
    {
        hide(CacheCore::well_formed);
        hide(replica_valid);
        hide(complete_receipts);
        lemma_core_wf_facts(before_core);
        lemma_core_wf_facts(after_core);
        lemma_core_frames_separated(before_core);
        let ghost src = before_stream.source().source();
        let ghost fp = CoreFootprint {
            touched_in_flight_frames: ISet::empty().insert(frame),
            written_in_flight_frames: ISet::empty().insert(frame),
            ..CoreFootprint::preserve_all(Some(timeline), Some(src))
        };
        assert(core_transition(before_core, after_core, fp)) by {
            reveal(core_transition);
            reveal(FrameTable::same_layout);
            reveal(FrameTable::same_directory);
            reveal(FrameTable::preserves_in_flight);
            assert(after_core.frames_spec().same_layout(&before_core.frames_spec()));
            assert(after_core.frames_spec().preserves_fenced_leases(&before_core.frames_spec()));
            assert(after_core.frames_spec().preserves_in_flight(
                &before_core.frames_spec(),
                Some(frame),
            ));
            assert(fenced_shares_preserved(before_core, after_core, fp.touched_fenced_shares));
            assert(after_core.frames_spec().versions_spec()@
                == before_core.frames_spec().versions_spec()@);
            assert(revoked_submap(
                before_core.ledger_spec()@.revoked,
                after_core.ledger_spec()@.revoked,
            ));
            assert forall|e: TransferEvent| #[trigger]
                after_core.ledger_spec()@.submitted.dom().contains(e)
                    && !before_core.ledger_spec()@.submitted.dom().contains(e) implies e.source
                == src && forall|f: FrameId|
                f != frame && f.0 < before_core.frames_spec().metas_spec().len()
                    && FrameTable::is_in_flight_state(
                    (#[trigger] before_core.frames_spec().meta(f)).state,
                ) ==> !after_core.ledger_spec()@.submitted.map()[e].access.writes.contains(
                    before_core.frames_spec().frame(f).slot.loc,
                ) by {
                assert(e == ev);
                assert forall|f: FrameId|
                    f != frame && f.0 < before_core.frames_spec().metas_spec().len()
                        && FrameTable::is_in_flight_state(
                        (#[trigger] before_core.frames_spec().meta(f)).state,
                    ) implies !after_core.ledger_spec()@.submitted.map()[ev].access.writes.contains(
                    before_core.frames_spec().frame(f).slot.loc,
                ) by {
                    if f.0 < frame.0 {
                        assert(before_core.frames_spec().frame(f).slot.loc
                            != before_core.frames_spec().frame(frame).slot.loc);
                    } else {
                        assert(before_core.frames_spec().frame(frame).slot.loc
                            != before_core.frames_spec().frame(f).slot.loc);
                    }
                }
            }
        }
        before_stream.lemma_source_kind();
        lemma_nvme_timeline_distinct_from_kind(nvme, before_core, timeline);
        lemma_peer_timeline_distinct_from_kind(peers, before_core, timeline);
        assert forall|h: int| 0 <= h < hosts@.len() implies (
        #[trigger] hosts@[h]).ctx.source@.source() != src by {
            assert(hosts@[h].well_formed(before_core));
        }
        assert forall|d: int| 0 <= d < devices@.len() implies device_puts_untouched(
            (#[trigger] devices@[d]).pending_puts_spec(),
            before_core,
            fp,
        ) by {
            let c = devices@[d];
            c.lemma_pending_put_model();
            let puts = c.pending_puts_spec();
            assert forall|i: int| 0 <= i < puts.len() implies (#[trigger] puts[i]).frame
                != frame by {
                c.lemma_pending_put_valid(before_core, i);
            }
        }
        #[cfg(feature = "nvme")]
        {
            assert forall|n: int| 0 <= n < nvme@.len() implies (
            #[trigger] nvme@[n]).pending_untouched(before_core, fp) by {
                let pending = nvme@[n].pending_transfers_spec();
                assert forall|k: int| 0 <= k < pending.len() implies ((
                #[trigger] pending[k]) matches Some(op) ==> !fp.touched_in_flight_frames.contains(
                    op.hop.dst_frame,
                )) by {
                    if pending[k].is_some() {
                        super::nvme_storage::lemma_nvme_op_valid_facts(&nvme@[n], before_core, k);
                    }
                }
            }
        }
        lemma_peer_pulls_untouched_not_checked_out_sealing(peers, before_core, fp);
        Self::lemma_preserve_siblings(
            before_core,
            after_core,
            fp,
            hosts,
            host_ctx,
            devices,
            nvme,
            peers,
        );
        if after_core.has_version_registry() {
            assert(after_core.all_versions_bound()) by {
                reveal(FrameTable::same_directory);
            }
        }
        assert(!after_core.frames_spec().versions_spec()@.contains_key(version)) by {
            reveal(CacheCore::well_formed);
            reveal(FrameTable::same_directory);
        }
        assert forall|d: int, i: int|
            0 <= d < devices@.len() && 0 <= i < (
            #[trigger] devices@[d]).pending_puts_spec().len() implies !(
        #[trigger] devices@[d].pending_puts_spec()[i]).publishes_new_version(version) by {
            devices@[d].lemma_pending_put_valid(before_core, i);
        }
        lemma_closure_step(
            before_stream.infos().map(),
            before_stream.tail(),
            before_ledger.submitted.map(),
            cited,
            ev,
            ev_info,
        );
        assert(after_core.timelines_spec().prefix_in(
            timeline,
            ticket.sequence(),
            closure_from(after_stream.infos().map(), after_stream.tail()),
        )) by {
            let s = ticket.sequence();
            let new_cl = closure_from(after_stream.infos().map(), after_stream.tail());
            assert forall|q: u64| 1 <= q <= s implies new_cl.contains(
                #[trigger] after_core.timelines_spec().events_spec()@[(timeline, q)],
            ) by {
                if q == s {
                    assert(after_core.timelines_spec().events_spec()@[(timeline, s)] == ev);
                } else {
                    assert(before_core.timelines_spec().next_seq_spec()[timeline as int] > 1);
                    assert(before_core.timelines_spec().events_spec()@[(timeline, q)]
                        == after_core.timelines_spec().events_spec()@[(timeline, q)]);
                    assert(closure_from(before_stream.infos().map(), before_stream.tail()).contains(
                        before_core.timelines_spec().events_spec()@[(timeline, q)],
                    ));
                }
            }
        }
    }
}

} // verus!
