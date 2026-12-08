use super::*;
use crate::backends::device::DeviceEvent;
#[cfg(verus_only)]
use crate::backends::device::{
    device_poll_footprint, device_put_bindings_covered, device_put_destinations_preserved,
    device_put_frames, device_put_frames_untouched, device_put_versions,
    valid_device_caller_stream, PendingDevicePublication, PendingDeviceWrite,
};
use transfer::cuda::{CudaEvent, CudaStream, EventStatus};

verus! {

impl DeviceSlice for CudaSlice<'_> {
    open spec fn well_formed(&self) -> bool {
        CudaSlice::well_formed(self)
    }

    open spec fn slot_ref(&self) -> SlotRef {
        CudaSlice::slot_ref(self)
    }

    open spec fn instance_id(&self) -> InstanceId {
        CudaSlice::instance_id(self)
    }

    open spec fn is_on_device(&self, device: DeviceId) -> bool {
        CudaSlice::kind(self) == CudaPointerKind::Device(device)
    }

    fn len(&self) -> usize {
        CudaSlice::len(self)
    }

    fn device_addr(&self) -> usize {
        CudaSlice::device_addr(self)
    }
}

impl DeviceStream for CudaStream {
    open spec fn well_formed(&self) -> bool {
        CudaStream::well_formed(self)
    }

    open spec fn source(&self) -> EventSourceToken {
        CudaStream::source(self)
    }

    open spec fn infos(&self) -> SubmittedMap {
        CudaStream::infos(self)
    }

    open spec fn tail(&self) -> ISet<TransferEvent> {
        CudaStream::tail(self)
    }

    open spec fn device_spec(&self) -> DeviceId {
        self.device()
    }

    open spec fn timeline_kind_spec(&self) -> TimelineKind {
        TimelineKind::CudaStream { device: self.device() }
    }

    open spec fn source_kind_valid(&self) -> bool {
        self.source().source().is_cuda_stream()
    }

    proof fn lemma_source_kind(&self) {
    }

    fn device_id(&self) -> DeviceId {
        CudaStream::device_id(self)
    }

    fn runtime_id(&self) -> u64 {
        CudaStream::runtime_id(self)
    }

    fn lemma_source_fresh(
        &self,
        Tracked(instance): Tracked<&TransferInstance>,
        Tracked(submitted): Tracked<&SubmittedMap>,
    ) {
        CudaStream::lemma_source_fresh(self, Tracked(instance), Tracked(submitted));
    }
}

impl DeviceEvent for CudaEvent {
    open spec fn well_formed(&self) -> bool {
        CudaEvent::well_formed(self)
    }

    open spec fn device_spec(&self) -> DeviceId {
        CudaEvent::device(self)
    }

    open spec fn observer_spec(&self) -> NodeId {
        CudaEvent::observer(self)
    }

    open spec fn recorded_spec(&self) -> ISet<TransferEvent> {
        CudaEvent::recorded(self)
    }

    open spec fn infos_spec(&self) -> SubmittedMap {
        CudaEvent::infos(self)
    }

    fn raw_handle(&self) -> usize {
        CudaEvent::raw_handle(self)
    }
}

pub open spec fn device_write(put: PendingGpuWrite) -> PendingDeviceWrite {
    PendingDeviceWrite {
        frame: put.frame,
        slot: put.slot@,
        publish: match put.action {
            PendingGpuAction::Publish { version, proof, only_if_current, .. } => Some(
                PendingDevicePublication {
                    version,
                    bytes: proof@.certificate.bytes,
                    only_if_current,
                },
            ),
            PendingGpuAction::Abort => None,
        },
    }
}

impl DeviceBackend for CudaBackend {
    type ArenaInit = CudaArenaInit;

    type Buffer = CudaBuffer;

    type Stream = CudaStream;

    type Event = CudaEvent;

    type Slice<'s> = CudaSlice<'s>;

    open spec fn well_formed(&self, core: &CacheCore) -> bool {
        CudaBackend::well_formed(self, core)
    }

    open spec fn same_config(&self, other: &Self) -> bool {
        &&& self.device_spec() == other.device_spec()
        &&& self.arena_spec() == other.arena_spec()
        &&& self.local_slot_spec() == other.local_slot_spec()
        &&& self.gpu_tier_spec() == other.gpu_tier_spec()
        &&& self.gpu_first_frame_spec() == other.gpu_first_frame_spec()
        &&& self.gpu_num_frames_spec() == other.gpu_num_frames_spec()
        &&& self.same_pinned_layout(other)
        &&& self.timeline_spec().timeline_id_spec() == other.timeline_spec().timeline_id_spec()
        &&& self.stream_spec().source().source() == other.stream_spec().source().source()
    }

    open spec fn device_spec(&self) -> DeviceId {
        CudaBackend::device_spec(self)
    }

    open spec fn device_tier_spec(&self) -> TierId {
        self.gpu_tier_spec()
    }

    open spec fn device_arena_spec(&self) -> ArenaId {
        self.arena_spec()
    }

    open spec fn device_local_slot_spec(&self) -> u8 {
        self.local_slot_spec()
    }

    open spec fn device_first_frame_spec(&self) -> FrameId {
        self.gpu_first_frame_spec()
    }

    open spec fn device_num_frames_spec(&self) -> u32 {
        self.gpu_num_frames_spec()
    }

    open spec fn timeline_id_spec(&self) -> TimelineId {
        self.timeline_spec().timeline_id_spec()
    }

    open spec fn event_source_spec(&self) -> EventSource {
        self.stream_spec().source().source()
    }

    open spec fn stream_spec(&self) -> Self::Stream {
        self.timeline_spec().stream_spec()
    }

    open spec fn buffer_spec(&self) -> Self::Buffer {
        self.gpu_buffer_spec()
    }

    open spec fn has_pinned_host_spec(&self) -> bool {
        self.pinned_host_spec().is_some()
    }

    open spec fn pinned_host_layout_spec(&self) -> Option<(TierId, FrameId, u32)> {
        match self.pinned_host_spec() {
            Some(host) => Some((host.tier_spec(), host.first_frame_spec(), host.num_frames_spec())),
            None => None,
        }
    }

    open spec fn pinned_host_matches(
        &self,
        tier: TierId,
        first_frame: FrameId,
        num_frames: u32,
    ) -> bool {
        self.pinned_host_layout_spec() == Some((tier, first_frame, num_frames))
    }

    open spec fn owns_device(&self, frame: FrameId) -> bool {
        self.owns_gpu(frame)
    }

    open spec fn owns_pinned_host(&self, frame: FrameId) -> bool {
        CudaBackend::owns_pinned_host(self, frame)
    }

    open spec fn active_put_count_spec(&self) -> usize {
        self.active_gpu_puts_spec().len()
    }

    open spec fn active_put_frames(&self) -> ISet<FrameId> {
        device_put_frames(self.pending_puts_spec())
    }

    open spec fn pending_puts_spec(&self) -> Seq<PendingDeviceWrite> {
        let puts = self.active_gpu_puts_spec()@;
        Seq::new(puts.len(), |i: int| device_write(puts[i]))
    }

    open spec fn pending_put_bindings_covered(
        &self,
        bindings: Map<VersionId, VersionBinding>,
    ) -> bool {
        cuda_puts_bindings_covered(self.active_gpu_puts_spec()@, bindings)
    }

    open spec fn pending_put_excludes_version(&self, version: VersionId) -> bool {
        !device_put_versions(self.pending_puts_spec()).contains(version)
    }

    open spec fn pending_put_excludes_frame(&self, frame: FrameId) -> bool {
        !self.active_put_frames().contains(frame)
    }

    open spec fn poll_footprint(&self) -> CoreFootprint {
        CudaBackend::poll_footprint(self)
    }

    open spec fn caller_stream_valid(
        &self,
        stream: Self::Stream,
        core: &CacheCore,
        timeline: TimelineId,
    ) -> bool {
        caller_stream_valid(stream, core, timeline, self.stream_spec())
    }

    open spec fn sync_points_valid(&self) -> bool {
        &&& self.gpu_sync_points_spec().len() == self.gpu_num_frames_spec() as usize
        &&& self.pinned_host_spec() matches Some(h) ==> h.sync_points_spec().len()
            == h.num_frames_spec() as usize
    }

    open spec fn frame_sync_point_spec(&self, frame: FrameId) -> SyncPoint {
        CudaBackend::frame_sync_point_spec(self, frame)
    }

    open spec fn sync_point_ready(&self, core: &CacheCore, point: SyncPoint) -> bool {
        self.timeline_spec().sync_point_ready(core, point)
    }

    proof fn lemma_device_layout(&self, core: &CacheCore) {
    }

    proof fn lemma_frame_ownership(&self, frame: FrameId) {
    }

    proof fn lemma_pinned_host_matches(&self, tier: TierId, first_frame: FrameId, num_frames: u32) {
    }

    proof fn lemma_same_config(&self, other: &Self) {
    }

    proof fn lemma_pending_put_model(&self) {
        broadcast use vstd::iset::group_iset_lemmas;

        let puts = self.active_gpu_puts@;
        let model = self.pending_puts_spec();
        let concrete = CudaBackend::poll_footprint(self);
        let generic = device_poll_footprint(self.timeline_id_spec(), model);
        let concrete_frames = concrete.touched_in_flight_frames;
        let generic_frames = generic.touched_in_flight_frames;
        assert(concrete_frames =~= generic_frames) by {
            assert forall|frame: FrameId| #[trigger]
                concrete_frames.contains(frame) implies generic_frames.contains(frame) by {
                let i = choose|i: int| 0 <= i < puts.len() && (#[trigger] puts[i]).frame == frame;
                assert(model[i].frame == frame);
            }
            assert forall|frame: FrameId| #[trigger]
                generic_frames.contains(frame) implies concrete_frames.contains(frame) by {
                let i = choose|i: int| 0 <= i < model.len() && (#[trigger] model[i]).frame == frame;
                assert(puts[i].frame == frame);
            }
        }
        let concrete_versions = concrete.versions.specific.unwrap();
        let generic_versions = generic.versions.specific.unwrap();
        assert(concrete_versions =~= generic_versions) by {
            assert forall|version: VersionId| #[trigger]
                concrete_versions.contains(version) implies generic_versions.contains(version) by {
                let i = choose|i: int|
                    0 <= i < puts.len() && (#[trigger] puts[i]).action.publishes_new_version(
                        version,
                    );
                assert(model[i].publishes_new_version(version));
            }
            assert forall|version: VersionId| #[trigger]
                generic_versions.contains(version) implies concrete_versions.contains(version) by {
                let i = choose|i: int|
                    0 <= i < model.len() && (#[trigger] model[i]).publishes_new_version(version);
                assert(puts[i].action.publishes_new_version(version));
            }
        }
    }

    proof fn lemma_pending_put_bindings(&self, bindings: Map<VersionId, VersionBinding>) {
        reveal(cuda_puts_bindings_covered);
        let puts = self.active_gpu_puts@;
        let model = self.pending_puts_spec();
        if cuda_puts_bindings_covered(puts, bindings) {
            assert forall|i: int| 0 <= i < model.len() implies match (#[trigger] model[i]).publish {
                Some(PendingDevicePublication { version, bytes, only_if_current: false }) => {
                    &&& bindings.contains_key(version)
                    &&& bindings[version].instance_id() == cluster_version_instance_id()
                    &&& bindings[version].key() == (version.origin_node as u64, version.seq)
                    &&& bindings[version].value() == bytes
                },
                _ => true,
            } by {
                assert(model[i] == device_write(puts[i]));
            }
        }
        if device_put_bindings_covered(model, bindings) {
            assert forall|i: int| 0 <= i < puts.len() implies match (#[trigger] puts[i]).action {
                PendingGpuAction::Publish { version, proof, only_if_current: false, .. } => {
                    &&& bindings.contains_key(version)
                    &&& bindings[version].instance_id() == cluster_version_instance_id()
                    &&& bindings[version].key() == (version.origin_node as u64, version.seq)
                    &&& bindings[version].value() == proof@.certificate.bytes
                },
                _ => true,
            } by {
                assert(model[i] == device_write(puts[i]));
            }
        }
    }

    proof fn lemma_pending_put_valid(&self, core: &CacheCore, i: int) {
        reveal(cuda_puts_valid);
        assert(self.active_gpu_puts@[i].valid(core, self.timeline.timeline_id));
    }

    proof fn preserve_across_core_transition(
        &self,
        before: &CacheCore,
        after: &CacheCore,
        fp: CoreFootprint,
    ) {
        let puts = self.active_gpu_puts@;
        let model = self.pending_puts_spec();
        if !fp.touched_in_flight_frames.is_empty() {
            assert(self.put_frames_untouched(before, fp.touched_in_flight_frames)) by {
                assert forall|i: int|
                    0 <= i < puts.len() && !(forall|f: FrameId| #[trigger]
                        fp.touched_in_flight_frames.contains(f) && f.0
                            < before.frames_spec().metas_spec().len()
                            ==> before.frames_spec().frame(
                            f,
                        ).token is None) implies !fp.touched_in_flight_frames.contains(
                    (#[trigger] puts[i]).frame,
                ) by {
                    assert(model[i] == device_write(puts[i]));
                }
            }
        }
        if !fp.written_in_flight_frames.is_empty() {
            assert(self.put_frames_untouched(before, fp.written_in_flight_frames)) by {
                assert forall|i: int|
                    0 <= i < puts.len() && !(forall|f: FrameId| #[trigger]
                        fp.written_in_flight_frames.contains(f) && f.0
                            < before.frames_spec().metas_spec().len()
                            ==> before.frames_spec().frame(
                            f,
                        ).token is None) implies !fp.written_in_flight_frames.contains(
                    (#[trigger] puts[i]).frame,
                ) by {
                    assert(model[i] == device_write(puts[i]));
                }
            }
        }
        let versions = fp.versions.specific.unwrap();
        if !versions.is_empty() {
            assert forall|i: int, v: VersionId|
                0 <= i < puts.len() && (#[trigger] puts[i].action.publishes_new_version(
                    v,
                )) implies !versions.contains(v) by {
                assert(model[i] == device_write(puts[i]));
                assert(model[i].publishes_new_version(v));
            }
        }
        lemma_core_transition_preserves_cuda(before, after, fp, self);
    }

    proof fn preserve_idle_across_core_transition(
        &self,
        before: &CacheCore,
        after: &CacheCore,
        fp: CoreFootprint,
    ) {
        lemma_core_transition_preserves_idle_cuda(before, after, fp, self);
    }

    proof fn prove_pending_destinations_preserved(
        &self,
        before: &CacheCore,
        tracked ghosts: &mut Map<nat, FrameGhost>,
        tracked ledger: &KnowledgeLedger,
        tracked instance: &TransferInstance,
    ) {
        let puts = self.active_gpu_puts@;
        lemma_prove_cuda_puts_dest_preserved(
            before,
            ghosts,
            ledger,
            instance,
            puts,
            self.timeline.timeline_id,
            puts.len(),
        );
        let model = self.pending_puts_spec();
        assert forall|i: int|
            0 <= i < model.len() && (
            #[trigger] model[i]).publish is Some implies preserves_destination(
            before.ledger_spec()@,
            *ledger,
            before.node(),
            model[i].slot.loc,
        ) by {
            assert(model[i] == device_write(puts[i]));
        }
    }

    proof fn preserve_across_core_transition_with_bindings(
        &self,
        before: &CacheCore,
        after: &CacheCore,
        tracked registry: &Option<VersionRegistry>,
        tracked bindings: &Map<VersionId, VersionBinding>,
        fp: CoreFootprint,
    ) {
        let puts = self.active_gpu_puts@;
        let model = self.pending_puts_spec();
        assert forall|i: int|
            0 <= i < puts.len() && (
            #[trigger] puts[i]).action is Publish implies preserves_destination(
            before.ledger_spec()@,
            after.ledger_spec()@,
            after.node(),
            puts[i].slot@.loc,
        ) by {
            reveal(core_transition);
            assert(model[i] == device_write(puts[i]));
        }
        lemma_core_transition_preserves_cuda_after_import(
            before,
            after,
            registry,
            bindings,
            fp,
            self,
        );
    }

    proof fn preserve_across_read_pin_op(
        &self,
        before: &CacheCore,
        after: &CacheCore,
        frame: FrameId,
    ) {
        lemma_preserve_cuda_after_read_pin(before, after, self, frame);
    }

    proof fn lemma_caller_stream_valid(
        &self,
        stream: Self::Stream,
        core: &CacheCore,
        timeline: TimelineId,
    ) {
    }

    proof fn preserve_caller_stream(
        &self,
        before: &CacheCore,
        after: &CacheCore,
        fp: CoreFootprint,
        stream: Self::Stream,
        timeline: TimelineId,
    ) {
        lemma_core_transition_preserves_caller_stream(
            before,
            after,
            fp,
            stream,
            timeline,
            self.stream_spec(),
        );
    }

    fn matches_core_host<H: HostSlabBackend>(&self, core: &CacheCore, host: &H) -> bool {
        let kinds = core.timelines().kinds();
        let timeline = self.timeline_id() as usize;
        if self.core_id != core.runtime_id() || timeline >= kinds.len() || self.active_put_count()
            != 0 {
            return false;
        }
        let kind = kinds[timeline];
        if !matches!(kind, TimelineKind::CudaStream { device } if device == self.device)
            || !core.matches_slab(
            self.gpu_tier,
            self.gpu_first_frame,
            self.gpu_num_frames,
            self.gpu_buffer.slot_len_val() as u64,
        ) {
            return false;
        }
        if let Some(pinned) = &self.pinned_host {
            pinned.tier.0 == host.host_tier_id().0 && pinned.first_frame.0
                == host.host_first_frame().0 && pinned.num_frames == host.host_num_frames()
        } else {
            true
        }
    }

    fn is_caller_timeline(core: &CacheCore, timeline: TimelineId, stream: &Self::Stream) -> bool {
        let index = timeline as usize;
        let kinds = core.timelines().kinds();
        if index >= kinds.len() {
            return false;
        }
        let kind = kinds[index];
        matches!(kind, TimelineKind::CudaStream { device } if device == stream.device_id())
    }

    proof fn preserve_across_tier_append(&self, before: &CacheCore, after: &CacheCore) {
        lemma_core_wf_facts(before);
        lemma_core_wf_facts(after);
        reveal(CacheCore::well_formed);
        reveal(cuda_puts_valid);
        reveal(cuda_puts_disjoint);
        reveal(cuda_put_events_covered);
        reveal(slab_bound_to_core);
        crate::backends::device::lemma_slab_bound_tier_append(
            before,
            after,
            self.gpu_tier,
            self.gpu_first_frame,
            self.gpu_num_frames,
            self.gpu_buffer.space(),
        );
        assert(self.timeline.well_formed(
            &after.timelines_spec(),
            after.node(),
            &after.ledger_spec()@,
        )) by {
            reveal(timeline::event_ring_valid);
            let tl = self.timeline.timeline_id;
            assert(after.timelines_spec().kinds_spec()[tl as int]
                == before.timelines_spec().kinds_spec()[tl as int]);
            assert(after.timelines_spec().next_seq_spec()[tl as int]
                == before.timelines_spec().next_seq_spec()[tl as int]);
            assert(after.timelines_spec().confirmed_seq_spec()[tl as int]
                == before.timelines_spec().confirmed_seq_spec()[tl as int]);
            assert(after.timelines_spec().prefix_in(
                tl,
                (after.timelines_spec().next_seq_spec()[tl as int] - 1) as u64,
                self.timeline.closure(),
            )) by {
                assert(before.timelines_spec().prefix_in(
                    tl,
                    (before.timelines_spec().next_seq_spec()[tl as int] - 1) as u64,
                    self.timeline.closure(),
                ));
                assert forall|s: u64|
                    1 <= s <= (after.timelines_spec().next_seq_spec()[tl as int]
                        - 1) as u64 implies self.timeline.closure().contains(
                    #[trigger] after.timelines_spec().events_spec()@[(tl, s)],
                ) by {
                    assert(after.timelines_spec().events_spec()@[(tl, s)]
                        == before.timelines_spec().events_spec()@[(tl, s)]);
                }
            }
            assert forall|i: int| 0 <= i < self.timeline.event_ring@.len() implies (
            #[trigger] self.timeline.event_ring@[i]).valid(
                &after.timelines_spec(),
                tl,
                self.timeline.device,
                after.node(),
                &after.ledger_spec()@,
            ) by {
                let slot = self.timeline.event_ring@[i];
                assert(slot.valid(
                    &before.timelines_spec(),
                    tl,
                    self.timeline.device,
                    before.node(),
                    &before.ledger_spec()@,
                ));
                assert forall|s: u64| 1 <= s <= slot.recorded_seq implies closure_from(
                    slot.event.infos().map(),
                    slot.event.recorded(),
                ).contains(#[trigger] after.timelines_spec().events_spec()@[(tl, s)]) by {
                    assert(after.timelines_spec().events_spec()@[(tl, s)]
                        == before.timelines_spec().events_spec()@[(tl, s)]);
                }
            }
        }
        assert forall|i: int| 0 <= i < self.active_gpu_puts@.len() implies (
        #[trigger] self.active_gpu_puts@[i]).valid(after, self.timeline.timeline_id) by {
            let p = self.active_gpu_puts@[i];
            assert(p.valid(before, self.timeline.timeline_id));
            assert(p.frame.0 < before.frames_spec().metas_spec().len());
            assert(after.frames_spec().ghosts_spec()@[p.frame.0 as nat]
                == before.frames_spec().ghosts_spec()@[p.frame.0 as nat]);
            assert(after.frames_spec().metas_spec()[p.frame.0 as int]
                == before.frames_spec().metas_spec()[p.frame.0 as int]);
            let s = p.ticket.sequence();
            if p.action is Publish {
                let proof_ev = p.action->Publish_proof@.events;
                assert forall|q_idx: int| 0 <= q_idx < proof_ev.len() implies cuda_event_at_prefix(
                    #[trigger] proof_ev[q_idx],
                    after.timelines_spec().events_spec()@,
                    self.timeline.timeline_id,
                    s,
                ) by {
                    let q = choose|q: u64|
                        1 <= q <= s && (#[trigger] before.timelines_spec().events_spec()@[(
                            self.timeline.timeline_id,
                            q,
                        )]) == proof_ev[q_idx] && proof_ev[q_idx].source.succeeds_on_observe();
                    assert(after.timelines_spec().events_spec()@[(self.timeline.timeline_id, q)]
                        == proof_ev[q_idx]);
                }
            }
        }
        if let Some(ref h) = self.pinned_host {
            reveal(PinnedHostSlab::well_formed);
            crate::backends::device::lemma_slab_bound_tier_append(
                before,
                after,
                h.tier,
                h.first_frame,
                h.num_frames,
                h.reg.space(),
            );
            assert(h.well_formed(after));
        }
    }

    open spec fn arena_init_valid(init: &Self::ArenaInit) -> bool {
        match *init {
            CudaArenaInit::Owned { .. } => true,
            CudaArenaInit::External { slab, .. } => slab.well_formed(),
        }
    }

    fn create_in_arena(
        core: &mut CacheCore,
        Tracked(instance): Tracked<&TransferInstance>,
        Tracked(alloc): Tracked<&mut AllocSource>,
        Tracked(stream_source): Tracked<EventSourceToken>,
        arena: ArenaId,
        local_slot: u8,
        frame_size: usize,
        reserved_prefix_blocks: u32,
        init: Self::ArenaInit,
    ) -> (r: BackendResult<Self>) {
        let res = match init {
            CudaArenaInit::Owned { device, num_frames, event_ring_len, rdma_capable } => {
                CudaBackend::new_in_arena(
                    core,
                    Tracked(instance),
                    Tracked(alloc),
                    Tracked(stream_source),
                    arena,
                    local_slot,
                    device,
                    num_frames,
                    event_ring_len,
                    rdma_capable,
                    frame_size,
                    reserved_prefix_blocks,
                )
            },
            CudaArenaInit::External { device, slab, num_frames, event_ring_len, rdma_capable } => {
                CudaBackend::from_external_slab_in_arena(
                    core,
                    Tracked(instance),
                    Tracked(alloc),
                    Tracked(stream_source),
                    arena,
                    local_slot,
                    device,
                    slab,
                    num_frames,
                    event_ring_len,
                    rdma_capable,
                    frame_size,
                    reserved_prefix_blocks,
                )
            },
        };
        proof {
            if res.is_err() {
                crate::backends::device::lemma_core_tier_append_refl(core);
            }
        }
        res
    }

    fn attach_pinned_host<H: HostSlabBackend>(&mut self, core: &CacheCore, host: &H) -> (r:
        BackendResult<()>) {
        CudaBackend::attach_pinned_host(self, core, host)
    }

    fn attach_external_pinned_host<H: HostSlabBackend>(&mut self, core: &CacheCore, host: &H) -> (r:
        BackendResult<()>) {
        CudaBackend::attach_external_pinned_host(self, core, host)
    }

    fn wait_event_on_stream(&mut self, core: &CacheCore, event: &Self::Event) -> (r: BackendResult<
        (),
    >) {
        CudaBackend::wait_event_on_stream(self, core, event)
    }

    fn device(&self) -> DeviceId {
        CudaBackend::device(self)
    }

    fn device_arena_id(&self) -> ArenaId {
        self.arena_id()
    }

    fn device_local_slot(&self) -> u8 {
        self.local_slot()
    }

    fn device_slot_index_of(&self, frame: FrameId) -> u32 {
        self.gpu_slot_index_of(frame)
    }

    fn is_device_owned(&self) -> bool {
        self.is_owned()
    }

    fn sync_point_event_raw_handle(&self, point: SyncPoint) -> Option<usize> {
        self.timeline.sync_point_event_raw_handle(point)
    }

    fn adopt_raw_stream(
        device: DeviceId,
        raw_stream: usize,
        Tracked(source): Tracked<EventSourceToken>,
    ) -> (r: BackendResult<Self::Stream>) {
        match CudaStream::adopt_raw(device, raw_stream, Tracked(source)) {
            Ok(s) => Ok(s),
            Err(e) => Err(cuda_error(e)),
        }
    }

    fn new_caller_stream(device: DeviceId, Tracked(source): Tracked<EventSourceToken>) -> (r:
        BackendResult<Self::Stream>) {
        match CudaStream::new(device, Tracked(source)) {
            Ok(s) => Ok(s),
            Err(e) => Err(cuda_error(e)),
        }
    }

    fn destroy_caller_stream(stream: Self::Stream) -> BackendResult<()> {
        match stream.destroy() {
            Ok(()) => Ok(()),
            Err(e) => Err(cuda_error(e)),
        }
    }

    fn new_caller_event(
        device: DeviceId,
        observer: Ghost<NodeId>,
        Tracked(instance): Tracked<&TransferInstance>,
    ) -> (r: BackendResult<Self::Event>) {
        match CudaEvent::new(device, observer, Tracked(instance)) {
            Ok(e) => Ok(e),
            Err(e) => Err(cuda_error(e)),
        }
    }

    fn destroy_caller_event(event: Self::Event) -> BackendResult<()> {
        match event.destroy() {
            Ok(()) => Ok(()),
            Err(e) => Err(cuda_error(e)),
        }
    }

    fn wait_caller_event(stream: &mut Self::Stream, event: &Self::Event) -> (r: BackendResult<()>) {
        match cuda::stream_wait_event(stream, event) {
            Ok(()) => Ok(()),
            Err(e) => Err(cuda_error(e)),
        }
    }

    fn device_tier_id(&self) -> TierId {
        self.gpu_tier_id()
    }

    fn device_first_frame(&self) -> FrameId {
        self.gpu_first_frame()
    }

    fn device_num_frames(&self) -> u32 {
        self.gpu_num_frames()
    }

    fn timeline_id(&self) -> TimelineId {
        CudaBackend::timeline_id(self)
    }

    fn stream(&self) -> &Self::Stream {
        CudaBackend::stream(self)
    }

    fn device_buffer(&self) -> &Self::Buffer {
        self.gpu_buffer()
    }

    fn has_pinned_host(&self) -> bool {
        CudaBackend::has_pinned_host(self)
    }

    fn pinned_host_tier(&self) -> Option<TierId> {
        CudaBackend::pinned_host_tier(self)
    }

    fn owns_device_frame(&self, frame: FrameId) -> bool {
        self.owns_gpu_frame(frame)
    }

    fn owns_pinned_host_frame(&self, frame: FrameId) -> bool {
        CudaBackend::owns_pinned_host_frame(self, frame)
    }

    fn device_frame_slice<'s>(&'s self, frame: FrameId) -> Option<Self::Slice<'s>> {
        if self.owns_gpu_frame(frame) {
            Some(self.gpu_frame_slice(frame))
        } else {
            None
        }
    }

    fn active_put_count(&self) -> usize {
        CudaBackend::active_put_count(self)
    }

    fn is_frame_ready(&self, core: &CacheCore, frame: FrameId) -> bool {
        CudaBackend::is_frame_ready(self, core, frame)
    }

    fn frame_sync_point(&self, frame: FrameId) -> SyncPoint {
        CudaBackend::frame_sync_point(self, frame)
    }

    fn is_sync_point_ready(&self, core: &CacheCore, point: SyncPoint) -> bool {
        proof {
            lemma_core_wf_facts(core);
        }
        self.timeline.is_sync_point_ready(core, point)
    }

    fn synchronize_caller_stream(
        stream: &Self::Stream,
        Tracked(instance): Tracked<&TransferInstance>,
    ) -> BackendResult<Tracked<Knows>> {
        match cuda::stream_synchronize(stream, Tracked(instance)) {
            Ok(knows) => Ok(knows),
            Err(error) => Err(cuda_error(error)),
        }
    }

    fn put_device<'s>(
        &mut self,
        core: &mut CacheCore,
        Tracked(instance): Tracked<&TransferInstance>,
        dst_tier: TierId,
        key: ObjectKey,
        src: &Self::Slice<'s>,
        Tracked(src_perm): Tracked<&mut ReadPerm>,
        Ghost(src_cert): Ghost<ValueCertificate>,
    ) -> BackendResult<(VersionId, FrameId, Ticket, SyncPoint)> {
        let ghost before = self.active_gpu_puts@;
        let ghost before_model = self.pending_puts_spec();
        let result = CudaBackend::put_gpu(
            self,
            core,
            Tracked(instance),
            dst_tier,
            key,
            src,
            Tracked(src_perm),
            Ghost(src_cert),
        );
        proof {
            let after = self.active_gpu_puts@;
            let after_model = self.pending_puts_spec();
            if after.len() == before.len() + 1 {
                assert(after_model =~= before_model.push(after_model.last()));
            }
        }
        result
    }

    fn put_device_sync<'s>(
        &self,
        core: &mut CacheCore,
        Tracked(instance): Tracked<&TransferInstance>,
        src_stream: &mut Self::Stream,
        src_timeline: TimelineId,
        key: ObjectKey,
        src: &Self::Slice<'s>,
        Tracked(src_perm): Tracked<&mut ReadPerm>,
        Ghost(src_cert): Ghost<ValueCertificate>,
    ) -> BackendResult<(VersionId, FrameId)> {
        CudaBackend::put_gpu_sync(
            self,
            core,
            Tracked(instance),
            src_stream,
            src_timeline,
            key,
            src,
            Tracked(src_perm),
            Ghost(src_cert),
        )
    }

    fn put_device_scatter<'s>(
        &mut self,
        core: &mut CacheCore,
        Tracked(instance): Tracked<&TransferInstance>,
        key: ObjectKey,
        srcs: &[Self::Slice<'s>],
        Tracked(src_perms): Tracked<&mut Map<int, ReadPerm>>,
        Ghost(src_certs): Ghost<Seq<ValueCertificate>>,
        Ghost(offsets): Ghost<Seq<usize>>,
        Ghost(bytes): Ghost<Seq<u8>>,
    ) -> BackendResult<(VersionId, FrameId, Ticket, SyncPoint)> {
        let ghost before = self.active_gpu_puts@;
        let ghost before_model = self.pending_puts_spec();
        let result = CudaBackend::put_gpu_scatter(
            self,
            core,
            Tracked(instance),
            key,
            srcs,
            Tracked(src_perms),
            Ghost(src_certs),
            Ghost(offsets),
            Ghost(bytes),
        );
        proof {
            let after = self.active_gpu_puts@;
            let after_model = self.pending_puts_spec();
            if after.len() == before.len() + 1 {
                assert(after_model =~= before_model.push(after_model.last()));
            }
        }
        result
    }

    fn get_into_device<'s>(
        &self,
        core: &mut CacheCore,
        Tracked(instance): Tracked<&TransferInstance>,
        Tracked(shares): Tracked<&mut ShareSource>,
        frame: FrameId,
        dst_stream: &mut Self::Stream,
        dst_timeline: TimelineId,
        dst: &Self::Slice<'s>,
        Tracked(dst_tok): Tracked<&mut SlotToken>,
    ) -> BackendResult<(VersionId, Ticket, Ghost<TransferEvent>)> {
        CudaBackend::get_into_gpu(
            self,
            core,
            Tracked(instance),
            Tracked(shares),
            frame,
            dst_stream,
            dst_timeline,
            dst,
            Tracked(dst_tok),
        )
    }

    fn get_into_device_scatter<'s>(
        &self,
        core: &mut CacheCore,
        Tracked(instance): Tracked<&TransferInstance>,
        Tracked(shares): Tracked<&mut ShareSource>,
        frame: FrameId,
        dst_stream: &mut Self::Stream,
        dst_timeline: TimelineId,
        dsts: &[Self::Slice<'s>],
        Tracked(dst_toks): Tracked<&mut Map<int, SlotToken>>,
        Ghost(offsets): Ghost<Seq<usize>>,
    ) -> Result<(VersionId, Ticket), (CoreError, Option<Ticket>, usize)> {
        CudaBackend::get_into_gpu_scatter(
            self,
            core,
            Tracked(instance),
            Tracked(shares),
            frame,
            dst_stream,
            dst_timeline,
            dsts,
            Tracked(dst_toks),
            Ghost(offsets),
        )
    }

    fn copy_into_mut_device(
        &self,
        core: &mut CacheCore,
        Tracked(instance): Tracked<&TransferInstance>,
        Tracked(shares): Tracked<&mut ShareSource>,
        src_frame: FrameId,
        dst_frame: FrameId,
        dst_stream: &mut Self::Stream,
        dst_timeline: TimelineId,
    ) -> BackendResult<(Ticket, Ghost<TransferEvent>)> {
        CudaBackend::copy_into_mut_gpu(
            self,
            core,
            Tracked(instance),
            Tracked(shares),
            src_frame,
            dst_frame,
            dst_stream,
            dst_timeline,
        )
    }

    fn copy_hop_device(
        &mut self,
        core: &mut CacheCore,
        Tracked(instance): Tracked<&TransferInstance>,
        Tracked(shares): Tracked<&mut ShareSource>,
        src_frame: FrameId,
        dst_tier: TierId,
    ) -> BackendResult<(FrameId, Ticket, SyncPoint)> {
        CudaBackend::copy_hop_cuda(
            self,
            core,
            Tracked(instance),
            Tracked(shares),
            src_frame,
            dst_tier,
        )
    }

    fn copy_hop_sync(
        &self,
        core: &mut CacheCore,
        Tracked(instance): Tracked<&TransferInstance>,
        Tracked(shares): Tracked<&mut ShareSource>,
        src_stream: &mut Self::Stream,
        src_timeline: TimelineId,
        src_frame: FrameId,
        dst_tier: TierId,
    ) -> BackendResult<(VersionId, FrameId)> {
        CudaBackend::copy_hop_sync(
            self,
            core,
            Tracked(instance),
            Tracked(shares),
            src_stream,
            src_timeline,
            src_frame,
            dst_tier,
        )
    }

    fn poll_completions(
        &mut self,
        core: &mut CacheCore,
        Tracked(instance): Tracked<&TransferInstance>,
    ) -> Result<DevicePollReport, (CoreError, DevicePollReport)> {
        let r = CudaBackend::poll_completions(self, core, Tracked(instance));
        proof {
            assert forall|i: int| 0 <= i < self.pending_puts_spec().len() implies old(
                self,
            ).pending_puts_spec().contains(#[trigger] self.pending_puts_spec()[i]) by {
                let j = choose|j: int|
                    0 <= j < old(self).active_gpu_puts_spec()@.len() && old(
                        self,
                    ).active_gpu_puts_spec()@[j] == self.active_gpu_puts_spec()@[i];
                assert(old(self).pending_puts_spec()[j] == self.pending_puts_spec()[i]);
            }
        }
        r
    }

    fn poll_completions_with_bindings(
        &mut self,
        core: &mut CacheCore,
        Tracked(instance): Tracked<&TransferInstance>,
        Tracked(pending_bindings): Tracked<&mut Map<VersionId, VersionBinding>>,
    ) -> Result<DevicePollReport, (CoreError, DevicePollReport)> {
        let r = CudaBackend::poll_completions_with_bindings(
            self,
            core,
            Tracked(instance),
            Tracked(pending_bindings),
        );
        proof {
            assert forall|i: int| 0 <= i < self.pending_puts_spec().len() implies old(
                self,
            ).pending_puts_spec().contains(#[trigger] self.pending_puts_spec()[i]) by {
                let j = choose|j: int|
                    0 <= j < old(self).active_gpu_puts_spec()@.len() && old(
                        self,
                    ).active_gpu_puts_spec()@[j] == self.active_gpu_puts_spec()@[i];
                assert(old(self).pending_puts_spec()[j] == self.pending_puts_spec()[i]);
            }
        }
        r
    }

    fn synchronize_device(
        &mut self,
        core: &mut CacheCore,
        Tracked(instance): Tracked<&TransferInstance>,
    ) -> BackendResult<DevicePollReport> {
        let r = CudaBackend::synchronize(self, core, Tracked(instance));
        proof {
            assert forall|i: int| 0 <= i < self.pending_puts_spec().len() implies old(
                self,
            ).pending_puts_spec().contains(#[trigger] self.pending_puts_spec()[i]) by {
                let j = choose|j: int|
                    0 <= j < old(self).active_gpu_puts_spec()@.len() && old(
                        self,
                    ).active_gpu_puts_spec()@[j] == self.active_gpu_puts_spec()@[i];
                assert(old(self).pending_puts_spec()[j] == self.pending_puts_spec()[i]);
            }
        }
        r
    }

    fn synchronize_device_with_bindings(
        &mut self,
        core: &mut CacheCore,
        Tracked(instance): Tracked<&TransferInstance>,
        Tracked(pending_bindings): Tracked<&mut Map<VersionId, VersionBinding>>,
    ) -> BackendResult<DevicePollReport> {
        let r = CudaBackend::synchronize_with_bindings(
            self,
            core,
            Tracked(instance),
            Tracked(pending_bindings),
        );
        proof {
            assert forall|i: int| 0 <= i < self.pending_puts_spec().len() implies old(
                self,
            ).pending_puts_spec().contains(#[trigger] self.pending_puts_spec()[i]) by {
                let j = choose|j: int|
                    0 <= j < old(self).active_gpu_puts_spec()@.len() && old(
                        self,
                    ).active_gpu_puts_spec()@[j] == self.active_gpu_puts_spec()@[i];
                assert(old(self).pending_puts_spec()[j] == self.pending_puts_spec()[i]);
            }
        }
        r
    }

    fn record_external_device_write<'s>(
        stream: &mut Self::Stream,
        event: &mut Self::Event,
        Tracked(instance): Tracked<&TransferInstance>,
        dst: &Self::Slice<'s>,
        Tracked(dst_tok): Tracked<&mut SlotToken>,
        Tracked(cited_infos): Tracked<&mut SubmittedMap>,
        Tracked(knows): Tracked<&Knows>,
        Ghost(cited): Ghost<ISet<TransferEvent>>,
    ) -> BackendResult<(Ghost<TransferEvent>, Tracked<Submitted>, Ghost<Seq<u8>>)> {
        match cuda::record_external_device_write(
            stream,
            event,
            Tracked(instance),
            dst,
            Tracked(dst_tok),
            Tracked(cited_infos),
            Tracked(knows),
            Ghost(cited),
        ) {
            Ok(out) => Ok(out),
            Err(e) => Err(cuda_error(e)),
        }
    }

    fn record_caller_stream_fence(
        stream: &mut Self::Stream,
        event: &mut Self::Event,
        Tracked(instance): Tracked<&TransferInstance>,
    ) -> BackendResult<(Ghost<TransferEvent>, Tracked<Submitted>)> {
        match cuda::record_stream_fence(stream, event, Tracked(instance)) {
            Ok(out) => Ok(out),
            Err(e) => Err(cuda_error(e)),
        }
    }

    fn query_caller_event(
        event: &Self::Event,
        Tracked(instance): Tracked<&TransferInstance>,
    ) -> BackendResult<Option<Tracked<Knows>>> {
        match cuda::event_query(event, Tracked(instance)) {
            Ok(EventStatus::Ready(knows)) => Ok(Some(knows)),
            Ok(EventStatus::NotReady) => Ok(None),
            Err(e) => Err(cuda_error(e)),
        }
    }
}

} // verus!
