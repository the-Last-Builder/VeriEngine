use super::boundary::{
    bind_caller_device_stream, is_caller_device_timeline, owns_caller_device_timeline,
};
#[cfg(verus_only)]
use super::nvme_storage::lemma_nvme_timeline_distinct_from_kind;
#[cfg(verus_only)]
use super::peer_storage::lemma_peer_timeline_distinct_from_kind;
use super::CacheEngine;
use crate::backends::BackendResult;
#[cfg(verus_only)]
use crate::backends::{
    lemma_core_transition_after_external_completion, lemma_core_transition_after_timeline_append,
    lemma_core_transition_external_event, CoreFootprint,
};
use crate::backends::{DeviceBackend, DeviceStream};
use crate::spec::{CoreError, Ticket, TimelineId};
use crate::timeline::TimelineKind;
use transfer::context::*;
#[cfg(verus_only)]
use transfer::domain::NodeId;
use transfer::transport::ByteTransport;
#[cfg(verus_only)]
use vericache_kernel::compose::*;
use vericache_kernel::spi::*;
use vstd::prelude::*;

verus! {

impl<T: ByteTransport, D: DeviceBackend> CacheEngine<T, D> {
    /// Register a timeline for a caller-owned stream or a custom adapter.
    pub fn register_timeline(&mut self, kind: TimelineKind) -> (r: BackendResult<TimelineId>)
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
        let ghost before = self.core;
        let timeline = self.core.register_timeline(kind)?;
        proof {
            lemma_core_transition_after_timeline_append(&before, &self.core);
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
        }
        Ok(timeline)
    }

    /// Record the observations from an operation on caller-owned Host memory.
    pub fn record_host_completion(&mut self, Tracked(completion): Tracked<Completion>)
        requires
            old(self).well_formed(),
            completion.submitted.instance_id() == old(self).core_spec().instance_id(),
            completion.knows.instance_id() == old(self).core_spec().instance_id(),
            completion.submitted.key().source.is_host(),
            completion.submitted.key().source != old(self).host_ctx_spec().source@.source(),
            forall|i: int|
                0 <= i < old(self).hosts_spec().len() ==> completion.submitted.key().source != (
                #[trigger] old(self).hosts_spec()[i]).ctx_spec().source@.source(),
            completion.submitted.value().preds.subset_of(
                old(self).core_spec().ledger_spec()@.submitted.dom(),
            ),
            old(self).core_spec().writes_disjoint_from_frames(
                completion.submitted.value().access.writes,
            ),
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).peers_spec() == old(self).peers_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            final(self).core_spec().spec_spec() == old(self).core_spec().spec_spec(),
    {
        let ghost before = self.core;
        let ghost source = completion.submitted.key().source;
        let ghost event = completion.submitted.key();
        self.core.record_disjoint_event(
            Tracked(completion.submitted),
            Tracked(Some(completion.knows)),
            Tracked(None),
        );
        proof {
            lemma_core_transition_external_event(&before, &self.core, None, event);
            assert forall|h: int| 0 <= h < self.hosts@.len() implies (
            #[trigger] self.hosts@[h]).ctx.source@.source() != source by {
                assert(self.hosts@[h] == old(self).hosts_spec()[h]);
                assert(self.hosts@[h].ctx_spec() == self.hosts@[h].ctx);
            }
            assert forall|di: int| 0 <= di < self.devices@.len() implies !((
            #[trigger] self.devices@[di]).event_source_spec().is_host()) by {
                self.devices@[di].lemma_device_layout(&before);
            }
            Self::lemma_preserve_siblings(
                &before,
                &self.core,
                CoreFootprint::preserve_all(None, Some(source)),
                &self.hosts,
                &self.host_ctx,
                &self.devices,
                &self.nvme,
                &self.peers,
            );
        }
    }

    /// Assign a ticket to a submission on a caller-owned device timeline.
    pub fn record_cuda_submission(
        &mut self,
        stream: &D::Stream,
        timeline: TimelineId,
        Tracked(receipt): Tracked<Submitted>,
    ) -> (r: BackendResult<Ticket>)
        requires
            old(self).well_formed(),
            stream.well_formed(),
            stream.source_kind_valid(),
            receipt.instance_id() == old(self).core_spec().instance_id(),
            receipt.key().observer == old(self).core_spec().node(),
            receipt.key().source == stream.source().source(),
            forall|d: int|
                0 <= d < old(self).devices_spec().len() ==> stream.source().source() != (
                #[trigger] old(self).devices_spec()[d]).event_source_spec(),
            receipt.value().preds.subset_of(old(self).core_spec().ledger_spec()@.submitted.dom()),
            old(self).core_spec().writes_disjoint_from_frames(receipt.value().access.writes),
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).peers_spec() == old(self).peers_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            final(self).core_spec().spec_spec() == old(self).core_spec().spec_spec(),
            r matches Ok(ticket) ==> final(self).core_spec().timelines_spec().valid_ticket(ticket)
                && ticket != Ticket::NONE && ticket.timeline_id() == timeline,
    {
        if !is_caller_device_timeline::<D>(&self.core, timeline, stream) {
            return Err(CoreError::InvalidArgument);
        }
        let mut di: usize = 0;
        while di < self.devices.len()
            invariant
                di <= self.devices@.len(),
                forall|k: int|
                    0 <= k < di ==> timeline != (#[trigger] self.devices@[k]).timeline_id_spec(),
            decreases self.devices@.len() - di,
        {
            if timeline == self.devices[di].timeline_id() || stream.runtime_id()
                == self.devices[di].stream().runtime_id() {
                return Err(CoreError::InvalidArgument);
            }
            di += 1;
        }
        if !bind_caller_device_stream(&mut self.caller_device_streams, timeline, stream) {
            return Err(CoreError::InvalidArgument);
        }
        let ghost before = self.core;
        let ghost event = receipt.key();
        let ticket = self.core.issue_ticket(timeline, Tracked(receipt))?;
        proof {
            lemma_core_transition_external_event(&before, &self.core, Some(timeline), event);
            stream.lemma_source_kind();
            lemma_nvme_timeline_distinct_from_kind(&self.nvme, &before, timeline);
            lemma_peer_timeline_distinct_from_kind(&self.peers, &before, timeline);
            assert forall|h: int| 0 <= h < self.hosts@.len() implies (
            #[trigger] self.hosts@[h]).ctx.source@.source() != event.source by {
                assert(self.hosts@[h].well_formed(&before));
            }
            assert forall|d: int| 0 <= d < self.devices@.len() implies (
            #[trigger] self.devices@[d]).event_source_spec() != event.source by {
                assert(self.devices@[d] == old(self).devices_spec()[d]);
            }
            Self::lemma_preserve_siblings(
                &before,
                &self.core,
                CoreFootprint::preserve_all(Some(timeline), Some(event.source)),
                &self.hosts,
                &self.host_ctx,
                &self.devices,
                &self.nvme,
                &self.peers,
            );
        }
        Ok(ticket)
    }

    /// Synchronize a caller stream before retiring its ticket.
    pub fn synchronize_caller_stream(
        &mut self,
        stream: &D::Stream,
        timeline: TimelineId,
        ticket: Ticket,
        Tracked(instance): Tracked<&TransferInstance>,
    ) -> (r: BackendResult<()>)
        requires
            old(self).well_formed(),
            stream.well_formed(),
            instance.id() == old(self).core_spec().instance_id(),
            stream.source().id() == instance.id(),
            stream.source().node() == old(self).core_spec().node(),
            ticket != Ticket::NONE ==> old(self).core_spec().timelines_spec().prefix_in(
                timeline,
                ticket.sequence(),
                foundation::tracked::closure_from(stream.infos().map(), stream.tail()),
            ),
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).peers_spec() == old(self).peers_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            final(self).core_spec().spec_spec() == old(self).core_spec().spec_spec(),
            r.is_ok() ==> final(self).core_spec().timelines_spec().retired(ticket),
    {
        if !is_caller_device_timeline::<D>(&self.core, timeline, stream) {
            return Err(CoreError::InvalidArgument);
        }
        let mut di: usize = 0;
        while di < self.devices.len()
            invariant
                di <= self.devices@.len(),
                forall|k: int|
                    0 <= k < di ==> timeline != (#[trigger] self.devices@[k]).timeline_id_spec(),
            decreases self.devices@.len() - di,
        {
            if timeline == self.devices[di].timeline_id() || stream.runtime_id()
                == self.devices[di].stream().runtime_id() {
                return Err(CoreError::InvalidArgument);
            }
            di += 1;
        }
        if !ticket.is_none() && (ticket.timeline() != timeline
            || !self.core.timelines().contains_ticket(ticket) || !owns_caller_device_timeline(
            &self.caller_device_streams,
            timeline,
            stream,
        )) {
            return Err(CoreError::InvalidArgument);
        }
        let Tracked(knows) = D::synchronize_caller_stream(stream, Tracked(instance))?;
        if ticket.is_none() || self.core.timelines().is_retired(ticket) {
            return Ok(());
        }
        let ghost before = self.core;
        let seq = ticket.seq();
        self.core.mark_timeline_complete(timeline, seq, Tracked(knows));
        proof {
            lemma_core_transition_after_external_completion(&before, &self.core, timeline);
            lemma_nvme_timeline_distinct_from_kind(&self.nvme, &before, timeline);
            lemma_peer_timeline_distinct_from_kind(&self.peers, &before, timeline);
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
        }
        Ok(())
    }
}

} // verus!
