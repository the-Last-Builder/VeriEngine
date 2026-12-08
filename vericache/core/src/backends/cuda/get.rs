#[cfg(verus_only)]
use super::copy::caller_stream_valid;
use super::*;
use crate::frame::*;
#[cfg(verus_only)]
use foundation::tracked::Frontier;
use transfer::cuda::{CudaSlice, CudaStream};

verus! {

impl CudaBackend {
    /// Asynchronously copy a published GPU or pinned-DRAM frame into caller's
    /// destination `CudaSlice` on caller's `dst_stream` using Ordered Handoff
    /// (`stream_wait_event` if frame's `SyncPoint` is pending), returning the
    /// lease ticket on `dst_timeline`.
    pub fn get_into_gpu(
        &self,
        core: &mut CacheCore,
        Tracked(instance): Tracked<&TransferInstance>,
        Tracked(shares): Tracked<&mut ShareSource>,
        frame: FrameId,
        dst_stream: &mut CudaStream,
        dst_timeline: TimelineId,
        dst: &CudaSlice,
        Tracked(dst_tok): Tracked<&mut SlotToken>,
    ) -> (r: BackendResult<(VersionId, Ticket, Ghost<TransferEvent>)>)
        requires
            old(core).well_formed(),
            self.well_formed(old(core)),
            caller_stream_valid(
                *old(dst_stream),
                old(core),
                dst_timeline,
                self.timeline_spec().stream_spec(),
            ),
            dst_timeline != self.timeline_spec().timeline_id_spec(),
            instance.id() == old(core).instance_id(),
            old(shares).well_formed(),
            old(shares).id() == old(core).instance_id(),
            old(shares).node() == old(core).node(),
            dst.well_formed(),
            dst.instance_id() == old(core).instance_id(),
            dst.slot_ref().loc.node == old(core).node(),
            dst.slot_ref().sub_len == old(core).frames_spec().tier_frame_size(self.gpu_tier_spec()),
            dst.slot_ref().loc.space.is_gpu() ==> dst.slot_ref().loc.space.gpu_device()
                == self.device_spec(),
            slot_is_owned(*old(dst_tok), old(core).instance_id(), dst.slot_ref().loc),
            write_admitted(slot_frontier(*old(dst_tok)), old(core).citations()),
            old(core).disjoint_from_published(ISet::empty().insert(dst.slot_ref().loc)),
            forall|f: FrameId|
                f.0 < old(core).frames_spec().metas_spec().len() ==> dst.slot_ref().loc != (
                #[trigger] old(core).frames_spec().frame(f)).slot.loc,
        ensures
            final(core).well_formed(),
            self.well_formed(final(core)),
            caller_stream_valid(
                *final(dst_stream),
                final(core),
                dst_timeline,
                self.timeline_spec().stream_spec(),
            ),
            final(dst_stream).source().source() == old(dst_stream).source().source(),
            final(shares).well_formed(),
            final(shares).id() == old(shares).id(),
            final(shares).node() == old(shares).node(),
            final(core).node_id_spec() == old(core).node_id_spec(),
            final(core).tiers_spec() == old(core).tiers_spec(),
            final(core).spec_spec() == old(core).spec_spec(),
            final(core).version_registry_spec() == old(core).version_registry_spec(),
            final(core).frames_spec().versions_spec()@ == old(core).frames_spec().versions_spec()@,
            core_transition(
                old(core),
                final(core),
                CoreFootprint::preserve_all(
                    Some(dst_timeline),
                    Some(old(dst_stream).source().source()),
                ),
            ),
            r matches Ok((version, ticket, ev)) ==> {
                &&& ticket != Ticket::NONE
                &&& ticket.timeline_id() == dst_timeline
                &&& final(core).spec_spec()@.versions.contains_key(version)
                &&& slot_owned(
                    *final(dst_tok),
                    old(core).instance_id(),
                    dst.slot_ref().loc,
                    Frontier { last_writer: Some(ev@), readers: ISet::empty() },
                )
            },
    {
        hide(CacheCore::well_formed);
        hide(replica_valid);
        hide(complete_receipts);
        let is_gpu = self.owns_gpu_frame(frame);
        let is_pinned = self.owns_pinned_host_frame(frame);
        if !is_gpu && !is_pinned {
            proof {
                lemma_core_transition_refl(
                    core,
                    CoreFootprint::preserve_all(
                        Some(dst_timeline),
                        Some(dst_stream.source().source()),
                    ),
                );
            }
            return Err(CoreError::UnsupportedTier);
        }
        let ghost before_core = *core;
        let (lease, version, Ghost(_cert), Tracked(src_cap)) = match core.acquire_local_lease(
            frame,
            false,
            Tracked(shares),
            Tracked(instance),
        ) {
            Ok(v) => v,
            Err(e) => {
                proof {
                    lemma_core_transition_refl(
                        core,
                        CoreFootprint::preserve_all(
                            Some(dst_timeline),
                            Some(dst_stream.source().source()),
                        ),
                    );
                }
                return Err(e);
            },
        };
        let ghost after_acq_core = *core;
        proof {
            lemma_core_wf_facts(core);
            lemma_core_transition_no_event(
                &before_core,
                core,
                Some(dst_timeline),
                Some(dst_stream.source().source()),
            );
            lemma_slab_bound_same_directory(
                &before_core,
                core,
                self.gpu_tier,
                self.gpu_first_frame,
                self.gpu_num_frames,
                self.gpu_buffer.space(),
            );
            if let Some(ref h) = self.pinned_host {
                lemma_slab_bound_same_directory(
                    &before_core,
                    core,
                    h.tier,
                    h.first_frame,
                    h.num_frames,
                    h.reg.space(),
                );
            }
            if is_gpu {
                lemma_slab_frame_slot(
                    core,
                    self.gpu_tier,
                    self.gpu_first_frame,
                    self.gpu_num_frames,
                    self.gpu_buffer.space(),
                    frame,
                );
            } else {
                let h = self.pinned_host.unwrap();
                lemma_slab_frame_slot(
                    core,
                    h.tier,
                    h.first_frame,
                    h.num_frames,
                    h.reg.space(),
                    frame,
                );
            }
        }
        let sp = self.frame_sync_point(frame);
        if let Err(e) = self.timeline.wait_sync_point(dst_stream, core, sp) {
            core.release_local_lease(
                lease,
                Tracked(src_cap),
                Ticket::NONE,
                Tracked(instance),
            ).unwrap();
            proof {
                lemma_slab_bound_same_directory(
                    &before_core,
                    core,
                    self.gpu_tier,
                    self.gpu_first_frame,
                    self.gpu_num_frames,
                    self.gpu_buffer.space(),
                );
                if let Some(ref h) = self.pinned_host {
                    lemma_slab_bound_same_directory(
                        &before_core,
                        core,
                        h.tier,
                        h.first_frame,
                        h.num_frames,
                        h.reg.space(),
                    );
                }
                lemma_cuda_timeline_preserved(&self.timeline, &before_core, core);
                lemma_cuda_events_preserved_same(
                    core.timelines_spec().events_spec()@,
                    self.timeline.timeline_id,
                    before_core.timelines_spec().next_seq_spec()[self.timeline.timeline_id as int],
                );
                lemma_cuda_ledger_writes_only_same(core.ledger_spec()@, None);
                lemma_cuda_puts_after_disjoint_step(
                    self.active_gpu_puts@,
                    &before_core,
                    core,
                    self.timeline.timeline_id,
                    None,
                    None,
                );
                lemma_core_transition_step_no_event(
                    &before_core,
                    &after_acq_core,
                    core,
                    Some(dst_timeline),
                    Some(dst_stream.source().source()),
                    None,
                    Some(lease.slot_spec()),
                );
            }
            return Err(e);
        }
        let src_slice = self.owned_src_slice(frame);
        let tracked mut src_perm = ReadPerm::Shared(src_cap);
        let copy_res = Self::enqueue_on_caller_stream(
            dst_stream,
            core,
            Tracked(instance),
            dst_timeline,
            dst,
            &src_slice,
            Tracked(&mut src_perm),
            Tracked(dst_tok),
            Ghost(self.timeline.stream),
        );
        let tracked src_cap = src_perm.into_shared();
        match copy_res {
            Err(e) => {
                core.release_local_lease(
                    lease,
                    Tracked(src_cap),
                    Ticket::NONE,
                    Tracked(instance),
                ).unwrap();
                proof {
                    lemma_slab_bound_same_directory(
                        &before_core,
                        core,
                        self.gpu_tier,
                        self.gpu_first_frame,
                        self.gpu_num_frames,
                        self.gpu_buffer.space(),
                    );
                    if let Some(ref h) = self.pinned_host {
                        lemma_slab_bound_same_directory(
                            &before_core,
                            core,
                            h.tier,
                            h.first_frame,
                            h.num_frames,
                            h.reg.space(),
                        );
                    }
                    lemma_cuda_timeline_preserved(&self.timeline, &before_core, core);
                    lemma_cuda_events_preserved_same(
                        core.timelines_spec().events_spec()@,
                        self.timeline.timeline_id,
                        before_core.timelines_spec().next_seq_spec()[self.timeline.timeline_id as int],
                    );
                    lemma_cuda_ledger_writes_only_same(core.ledger_spec()@, None);
                    lemma_cuda_puts_after_disjoint_step(
                        self.active_gpu_puts@,
                        &before_core,
                        core,
                        self.timeline.timeline_id,
                        None,
                        None,
                    );
                    lemma_core_transition_step_no_event(
                        &before_core,
                        &after_acq_core,
                        core,
                        Some(dst_timeline),
                        Some(dst_stream.source().source()),
                        None,
                        Some(lease.slot_spec()),
                    );
                }
                Err(e)
            },
            Ok((ev, ticket)) => {
                let ghost after_copy_core = *core;
                proof {
                    assert(src_cap.frontier().readers =~= ISet::empty().insert(ev@));
                    lemma_returned_reads_by_ticket(core, frame, src_cap, ticket);
                    assert(core.ledger_spec()@.submitted.dom()
                        =~= after_acq_core.ledger_spec()@.submitted.dom().insert(ev@));
                    lemma_core_transition_step_single_event(
                        &before_core,
                        &after_acq_core,
                        core,
                        dst_timeline,
                        dst_stream.source().source(),
                        ev@,
                        dst.slot_ref().loc,
                    );
                }
                core.release_local_lease(
                    lease,
                    Tracked(src_cap),
                    ticket,
                    Tracked(instance),
                ).unwrap();
                proof {
                    lemma_core_wf_facts(core);
                    lemma_slab_bound_same_directory(
                        &before_core,
                        core,
                        self.gpu_tier,
                        self.gpu_first_frame,
                        self.gpu_num_frames,
                        self.gpu_buffer.space(),
                    );
                    if let Some(ref h) = self.pinned_host {
                        lemma_slab_bound_same_directory(
                            &before_core,
                            core,
                            h.tier,
                            h.first_frame,
                            h.num_frames,
                            h.reg.space(),
                        );
                    }
                    lemma_cuda_timeline_preserved(&self.timeline, &before_core, core);
                    lemma_cuda_events_preserved_insert(
                        before_core.timelines_spec().events_spec()@,
                        core.timelines_spec().events_spec()@,
                        self.timeline.timeline_id,
                        before_core.timelines_spec().next_seq_spec()[self.timeline.timeline_id as int],
                        dst_timeline,
                        ticket.sequence(),
                        ev@,
                    );
                    lemma_cuda_ledger_writes_only_insert(
                        before_core.ledger_spec()@,
                        core.ledger_spec()@,
                        ev@,
                        core.ledger_spec()@.submitted.map()[ev@],
                        dst.slot_ref().loc,
                    );
                    lemma_cuda_puts_after_disjoint_step(
                        self.active_gpu_puts@,
                        &before_core,
                        core,
                        self.timeline.timeline_id,
                        None,
                        Some(dst.slot_ref().loc),
                    );
                    lemma_core_transition_step_no_event(
                        &before_core,
                        &after_copy_core,
                        core,
                        Some(dst_timeline),
                        Some(dst_stream.source().source()),
                        None,
                        Some(lease.slot_spec()),
                    );
                }
                Ok((version, ticket, ev))
            },
        }
    }

    proof fn lemma_copy_mut_dst_admitted(core: &CacheCore, dst_frame: FrameId)
        requires
            core.well_formed(),
            dst_frame.0 < core.frames_spec().metas_spec().len(),
            core.frames_spec().meta(dst_frame).state == STATE_MUTABLE,
            !core.frames_spec().meta(dst_frame).queued(),
            !core.frames_spec().meta(dst_frame).reserved(),
            !core.frames_spec().meta(dst_frame).token_checked_out(),
            core.frames_spec().meta(dst_frame).active_local_reads == 0,
            !core.frames_spec().meta(dst_frame).overflow(),
            core.timelines_spec().retired(core.frames_spec().meta(dst_frame).last_write_ticket),
            forall|j: int|
                0 <= j < 4 ==> core.timelines_spec().retired(
                    #[trigger] core.frames_spec().meta(dst_frame).inline_read_tickets[j],
                ),
        ensures
            core.frames_spec().frame(dst_frame).token is Some,
            slot_is_owned(
                core.frames_spec().frame(dst_frame).token->Some_0,
                core.instance_id(),
                core.frames_spec().frame(dst_frame).slot.loc,
            ),
            write_admitted(
                slot_frontier(core.frames_spec().frame(dst_frame).token->Some_0),
                core.citations(),
            ),
    {
        reveal(CacheCore::well_formed);
        let m = core.frames_spec().meta(dst_frame);
        let g = core.frames_spec().frame(dst_frame);
        let tl_tbl = core.timelines_spec();
        let led = core.ledger_spec()@;
        assert(core.frames_spec().valid_frame(dst_frame, core.kernel_view()));
        assert(tl_tbl.well_formed(core.instance_id(), core.node(), &led));
        assert(m.valid_tickets(&tl_tbl));
        assert(m.ticket(4) == m.last_write_ticket);
        if let Some(w) = g.frontier().last_writer {
            if !core.citations().contains(w) {
                let lw = m.last_write_ticket;
                assert(lw != Ticket::NONE);
                assert(tl_tbl.valid_ticket(lw));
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
                assert(tl_tbl.issued(lw.timeline_id(), s));
                assert(tl_tbl.events_spec()@.contains_key((lw.timeline_id(), s)));
                assert(s <= tl_tbl.confirmed_seq_spec()[lw.timeline_id() as int]);
                assert(tl_tbl.observed(lw.timeline_id(), s, core.node(), led.knows));
                assert(led.submitted.dom().contains(w));
                assert(led.knows.set().contains((core.node(), w)));
                assert(core.citations().contains(w));
            }
        }
        assert forall|r: TransferEvent| #[trigger]
            g.frontier().readers.contains(r) implies core.citations().contains(r) by {
            if !core.citations().contains(r) {
                assert(m.accounts(
                    core.frames_spec().ovf(dst_frame),
                    &tl_tbl,
                    core.node(),
                    &led,
                    r,
                ));
                let (t, s) = choose|t: TimelineId, s: u64|
                    tl_tbl.issued(t, s) && #[trigger] tl_tbl.events_spec()@[(t, s)] == r
                        && m.bounds_reader(core.frames_spec().ovf(dst_frame), t, s);
                let j = choose|j: int|
                    0 <= j < 4 && {
                        let k = #[trigger] m.inline_read_tickets[j];
                        k != Ticket::NONE && k.timeline_id() == t && s <= k.sequence()
                    };
                let k = m.inline_read_tickets[j];
                assert(m.ticket(j) == k);
                assert(tl_tbl.valid_ticket(k));
                assert(tl_tbl.events_spec()@.contains_key((t, s)));
                assert(s <= tl_tbl.confirmed_seq_spec()[t as int]);
                assert(tl_tbl.observed(t, s, core.node(), led.knows));
                assert(led.submitted.dom().contains(r));
                assert(led.knows.set().contains((core.node(), r)));
                assert(core.citations().contains(r));
            }
        }
    }

    proof fn lemma_copy_mut_src_admitted(core: &CacheCore, src_frame: FrameId)
        requires
            core.well_formed(),
            src_frame.0 < core.frames_spec().metas_spec().len(),
            core.frames_spec().frame(src_frame).token is Some,
            core.timelines_spec().retired(core.frames_spec().meta(src_frame).last_write_ticket),
        ensures
            read_admitted(core.frames_spec().frame(src_frame).frontier(), core.citations()),
    {
        reveal(CacheCore::well_formed);
        let m = core.frames_spec().meta(src_frame);
        let g = core.frames_spec().frame(src_frame);
        let tl_tbl = core.timelines_spec();
        let led = core.ledger_spec()@;
        assert(core.frames_spec().valid_frame(src_frame, core.kernel_view()));
        assert(tl_tbl.well_formed(core.instance_id(), core.node(), &led));
        assert(m.valid_tickets(&tl_tbl));
        assert(m.ticket(4) == m.last_write_ticket);
        if let Some(w) = g.frontier().last_writer {
            if !core.citations().contains(w) {
                let lw = m.last_write_ticket;
                assert(lw != Ticket::NONE);
                assert(tl_tbl.valid_ticket(lw));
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

    proof fn lemma_copy_mut_finish_transition(
        &self,
        before_core: &CacheCore,
        after_core: &CacheCore,
        src_frame: FrameId,
        dst_frame: FrameId,
        dst_timeline: TimelineId,
        dst_stream_src: EventSource,
        ev_opt: Option<(TransferEvent, u64)>,
        lease_slot: u32,
    )
        requires
            before_core.well_formed(),
            after_core.well_formed(),
            self.well_formed(before_core),
            dst_timeline < before_core.timelines_spec().count_spec(),
            dst_timeline != self.timeline.timeline_id,
            dst_stream_src != self.timeline.stream.source().source(),
            src_frame.0 < before_core.frames_spec().metas_spec().len(),
            dst_frame.0 < before_core.frames_spec().metas_spec().len(),
            before_core.frames_spec().meta(dst_frame).state == STATE_MUTABLE,
            before_core.frames_spec().meta(src_frame).state == STATE_PUBLISHED
                || before_core.frames_spec().meta(src_frame).state == STATE_MUTABLE || (
            before_core.frames_spec().meta(src_frame).state == STATE_SEALING && (
            before_core.frames_spec().meta(src_frame).last_write_ticket == Ticket::NONE
                || before_core.frames_spec().meta(src_frame).last_write_ticket.timeline_id()
                != self.timeline.timeline_id)),
            after_core.node_id_spec() == before_core.node_id_spec(),
            after_core.instance_id() == before_core.instance_id(),
            after_core.tiers_spec() == before_core.tiers_spec(),
            after_core.spec_spec() == before_core.spec_spec(),
            after_core.version_registry_spec() == before_core.version_registry_spec(),
            after_core.next_version_seq_spec() == before_core.next_version_seq_spec(),
            after_core.version_seq_limit_spec() == before_core.version_seq_limit_spec(),
            after_core.frames_spec().same_directory(&before_core.frames_spec()),
            after_core.frames_spec().preserves_fenced_leases(&before_core.frames_spec()),
            after_core.active_leases_spec().len() == before_core.active_leases_spec().len(),
            (lease_slot as usize) < before_core.active_leases_spec().len(),
            before_core.active_leases_spec()[lease_slot as int].is_none(),
            forall|s: int|
                0 <= s < before_core.active_leases_spec().len() && s != lease_slot as int
                    ==> #[trigger] after_core.active_leases_spec()[s]
                    == before_core.active_leases_spec()[s],
            forall|f: FrameId|
                f.0 < before_core.frames_spec().metas_spec().len()
                    && FrameTable::is_in_flight_state(
                    (#[trigger] before_core.frames_spec().meta(f)).state,
                ) && f != dst_frame && f != src_frame ==> {
                    &&& after_core.frames_spec().meta(f) == before_core.frames_spec().meta(f)
                    &&& after_core.frames_spec().ovf(f) == before_core.frames_spec().ovf(f)
                    &&& after_core.frames_spec().frame(f) == before_core.frames_spec().frame(f)
                },
            match ev_opt {
                None => {
                    &&& after_core.timelines_spec() == before_core.timelines_spec()
                    &&& after_core.ledger_spec() == before_core.ledger_spec()
                },
                Some((ev, seq)) => {
                    &&& seq == before_core.timelines_spec().next_seq_spec()[dst_timeline as int]
                    &&& after_core.timelines_spec().count_spec()
                        == before_core.timelines_spec().count_spec()
                    &&& after_core.timelines_spec().kinds_spec()
                        == before_core.timelines_spec().kinds_spec()
                    &&& after_core.timelines_spec().confirmed_seq_spec()
                        == before_core.timelines_spec().confirmed_seq_spec()
                    &&& after_core.timelines_spec().next_seq_spec()@
                        == before_core.timelines_spec().next_seq_spec()@.update(
                        dst_timeline as int,
                        (seq + 1) as u64,
                    )
                    &&& after_core.timelines_spec().events_spec()@
                        == before_core.timelines_spec().events_spec()@.insert(
                        (dst_timeline, seq),
                        ev,
                    )
                    &&& !before_core.ledger_spec()@.submitted.dom().contains(ev)
                    &&& ev.source == dst_stream_src
                    &&& after_core.ledger_spec()@.submitted.dom()
                        == before_core.ledger_spec()@.submitted.dom().insert(ev)
                    &&& before_core.ledger_spec()@.submitted.map().submap_of(
                        after_core.ledger_spec()@.submitted.map(),
                    )
                    &&& after_core.ledger_spec()@.submitted.map()[ev].access.writes
                        == ISet::empty().insert(before_core.frames_spec().frame(dst_frame).slot.loc)
                    &&& after_core.ledger_spec()@.knows == before_core.ledger_spec()@.knows
                    &&& after_core.ledger_spec()@.succeeded == before_core.ledger_spec()@.succeeded
                    &&& after_core.ledger_spec()@.revoked == before_core.ledger_spec()@.revoked
                },
            },
        ensures
            after_core.frames_spec().versions_spec()@ == before_core.frames_spec().versions_spec()@,
            core_transition(
                before_core,
                after_core,
                CoreFootprint {
                    touched_in_flight_frames: ISet::empty().insert(dst_frame).insert(src_frame),
                    written_in_flight_frames: ISet::empty().insert(dst_frame),
                    ..CoreFootprint::preserve_all(Some(dst_timeline), Some(dst_stream_src))
                },
            ),
            self.well_formed(after_core),
    {
        hide(CacheCore::well_formed);
        hide(replica_valid);
        hide(complete_receipts);
        lemma_core_wf_facts(before_core);
        lemma_core_wf_facts(after_core);
        lemma_core_frames_separated(before_core);
        let fp = CoreFootprint {
            touched_in_flight_frames: ISet::empty().insert(dst_frame).insert(src_frame),
            written_in_flight_frames: ISet::empty().insert(dst_frame),
            ..CoreFootprint::preserve_all(Some(dst_timeline), Some(dst_stream_src))
        };
        assert(after_core.frames_spec().versions_spec()@
            == before_core.frames_spec().versions_spec()@) by {
            reveal(FrameTable::same_directory);
        }
        assert(core_transition(before_core, after_core, fp)) by {
            reveal(core_transition);
            reveal(FrameTable::same_layout);
            reveal(FrameTable::same_directory);
            assert(after_core.frames_spec().same_layout(&before_core.frames_spec()));
            assert(fenced_shares_preserved(before_core, after_core, fp.touched_fenced_shares));
            if let Some((ev, _seq)) = ev_opt {
                assert forall|e: TransferEvent| #[trigger]
                    after_core.ledger_spec()@.submitted.dom().contains(e)
                        && !before_core.ledger_spec()@.submitted.dom().contains(e) implies e.source
                    == dst_stream_src && forall|f: FrameId|
                    f != dst_frame && f.0 < before_core.frames_spec().metas_spec().len()
                        && FrameTable::is_in_flight_state(
                        (#[trigger] before_core.frames_spec().meta(f)).state,
                    ) ==> !after_core.ledger_spec()@.submitted.map()[e].access.writes.contains(
                        before_core.frames_spec().frame(f).slot.loc,
                    ) by {
                    assert(e == ev);
                    assert forall|f: FrameId|
                        f != dst_frame && f.0 < before_core.frames_spec().metas_spec().len()
                            && FrameTable::is_in_flight_state(
                            (#[trigger] before_core.frames_spec().meta(f)).state,
                        ) implies !after_core.ledger_spec()@.submitted.map()[ev].access.writes.contains(
                    before_core.frames_spec().frame(f).slot.loc) by {
                        if f.0 < dst_frame.0 {
                            assert(before_core.frames_spec().frame(f).slot.loc
                                != before_core.frames_spec().frame(dst_frame).slot.loc);
                        } else {
                            assert(before_core.frames_spec().frame(dst_frame).slot.loc
                                != before_core.frames_spec().frame(f).slot.loc);
                        }
                    }
                }
            }
        }
        assert(self.pending_untouched(before_core, fp)) by {
            reveal(cuda_puts_valid);
            assert forall|i: int|
                0 <= i < self.active_gpu_puts@.len() implies !fp.touched_in_flight_frames.contains(
                (#[trigger] self.active_gpu_puts@[i]).frame,
            ) && !fp.written_in_flight_frames.contains(self.active_gpu_puts@[i].frame) by {
                assert(self.active_gpu_puts@[i].valid(before_core, self.timeline.timeline_id));
            }
        }
        lemma_core_transition_preserves_cuda(before_core, after_core, fp, self);
    }

    fn copy_into_mut_gpu_enqueue(
        &self,
        core: &mut CacheCore,
        Tracked(instance): Tracked<&TransferInstance>,
        src_frame: FrameId,
        dst_frame: FrameId,
        dst_stream: &mut CudaStream,
        dst_timeline: TimelineId,
        lease: ReadLeaseHandle,
        Tracked(src_cap): Tracked<ShareCap>,
        Tracked(dst_tok): Tracked<SlotToken>,
        old_dst_lw: Ticket,
        Ghost(before_core): Ghost<CacheCore>,
        Ghost(after_acq_core): Ghost<CacheCore>,
    ) -> (r: BackendResult<(Ticket, Ghost<TransferEvent>)>)
        requires
            before_core.well_formed(),
            old(core).well_formed(),
            self.well_formed(&before_core),
            caller_stream_valid(
                *old(dst_stream),
                old(core),
                dst_timeline,
                self.timeline_spec().stream_spec(),
            ),
            dst_timeline != self.timeline_spec().timeline_id_spec(),
            instance.id() == before_core.instance_id(),
            src_frame != dst_frame,
            src_frame.0 < before_core.frames_spec().metas_spec().len(),
            dst_frame.0 < before_core.frames_spec().metas_spec().len(),
            self.owns_gpu(src_frame) || self.owns_pinned_host(src_frame),
            self.owns_gpu(dst_frame) || self.owns_pinned_host(dst_frame),
            !(self.owns_pinned_host(src_frame) && self.owns_pinned_host(dst_frame)),
            before_core.frames_spec().meta(dst_frame).state == STATE_MUTABLE,
            before_core.frames_spec().meta(dst_frame).last_write_ticket == old_dst_lw,
            before_core.frames_spec().meta(src_frame).state == STATE_PUBLISHED
                || before_core.frames_spec().meta(src_frame).state == STATE_MUTABLE || (
            before_core.frames_spec().meta(src_frame).state == STATE_SEALING && (
            before_core.frames_spec().meta(src_frame).last_write_ticket == Ticket::NONE
                || before_core.frames_spec().meta(src_frame).last_write_ticket.timeline_id()
                != self.timeline.timeline_id)),
            old(core).node_id_spec() == before_core.node_id_spec(),
            old(core).instance_id() == before_core.instance_id(),
            old(core).tiers_spec() == before_core.tiers_spec(),
            old(core).spec_spec() == before_core.spec_spec(),
            old(core).version_registry_spec() == before_core.version_registry_spec(),
            old(core).next_version_seq_spec() == before_core.next_version_seq_spec(),
            old(core).version_seq_limit_spec() == before_core.version_seq_limit_spec(),
            old(core).timelines_spec() == before_core.timelines_spec(),
            old(core).ledger_spec() == before_core.ledger_spec(),
            old(core).frames_spec().same_directory(&before_core.frames_spec()),
            old(core).frames_spec().preserves_fenced_leases(&before_core.frames_spec()),
            old(core).active_leases_spec().len() == before_core.active_leases_spec().len(),
            (lease.slot_spec() as usize) < before_core.active_leases_spec().len(),
            before_core.active_leases_spec()[lease.slot_spec() as int].is_none(),
            forall|s: int|
                0 <= s < before_core.active_leases_spec().len() && s != lease.slot_spec() as int
                    ==> #[trigger] old(core).active_leases_spec()[s]
                    == before_core.active_leases_spec()[s],
            old(core).active_lease_matches(lease),
            lease.frame_spec() == src_frame,
            forall|f: FrameId|
                f.0 < before_core.frames_spec().metas_spec().len()
                    && FrameTable::is_in_flight_state(
                    (#[trigger] before_core.frames_spec().meta(f)).state,
                ) && f != dst_frame && f != src_frame ==> {
                    &&& old(core).frames_spec().meta(f) == before_core.frames_spec().meta(f)
                    &&& old(core).frames_spec().ovf(f) == before_core.frames_spec().ovf(f)
                    &&& old(core).frames_spec().frame(f) == before_core.frames_spec().frame(f)
                },
            ReadPerm::Shared(src_cap).valid_cooperative(
                before_core.instance_id(),
                before_core.frames_spec().frame(src_frame).slot.loc,
            ),
            src_cap.share() == old(
                core,
            ).active_leases_spec()[lease.slot_spec() as int]->Some_0.share@,
            src_cap.frontier().readers == ISet::empty(),
            read_admitted(src_cap.frontier(), old(core).citations()),
            old(core).frames_spec().meta(dst_frame).state == STATE_SEALING,
            !old(core).frames_spec().meta(dst_frame).queued(),
            !old(core).frames_spec().meta(dst_frame).reserved(),
            old(core).frames_spec().meta(dst_frame).token_checked_out(),
            old(core).frames_spec().frame(dst_frame).token is None,
            old(core).frames_spec().frame(dst_frame).bound_key is None,
            old(core).frames_spec().frame(dst_frame).bound_version is None,
            slot_is_owned(
                dst_tok,
                before_core.instance_id(),
                before_core.frames_spec().frame(dst_frame).slot.loc,
            ),
            write_admitted(slot_frontier(dst_tok), old(core).citations()),
            after_acq_core.frames_spec().frame(dst_frame).slot == before_core.frames_spec().frame(
                dst_frame,
            ).slot,
            old(core).frames_spec().frame(dst_frame).slot == before_core.frames_spec().frame(
                dst_frame,
            ).slot,
            old(core).frames_spec().frame(src_frame).slot == before_core.frames_spec().frame(
                src_frame,
            ).slot,
            slab_bound_to_core(
                old(core),
                self.gpu_tier,
                self.gpu_first_frame,
                self.gpu_num_frames,
                self.gpu_buffer.space(),
            ),
            self.pinned_host_spec() matches Some(h) ==> slab_bound_to_core(
                old(core),
                h.tier_spec(),
                h.first_frame_spec(),
                h.num_frames_spec(),
                h.reg.space(),
            ),
        ensures
            final(core).well_formed(),
            self.well_formed(final(core)),
            caller_stream_valid(
                *final(dst_stream),
                final(core),
                dst_timeline,
                self.timeline_spec().stream_spec(),
            ),
            final(dst_stream).source().source() == old(dst_stream).source().source(),
            final(core).node_id_spec() == before_core.node_id_spec(),
            final(core).tiers_spec() == before_core.tiers_spec(),
            final(core).spec_spec() == before_core.spec_spec(),
            final(core).version_registry_spec() == before_core.version_registry_spec(),
            final(core).frames_spec().versions_spec()@
                == before_core.frames_spec().versions_spec()@,
            core_transition(
                &before_core,
                final(core),
                CoreFootprint {
                    touched_in_flight_frames: ISet::empty().insert(dst_frame).insert(src_frame),
                    written_in_flight_frames: ISet::empty().insert(dst_frame),
                    ..CoreFootprint::preserve_all(
                        Some(dst_timeline),
                        Some(old(dst_stream).source().source()),
                    )
                },
            ),
            r matches Ok((ticket, _)) ==> ticket != Ticket::NONE && ticket.timeline_id()
                == dst_timeline && final(core).frames_spec().meta(dst_frame).state == STATE_SEALING
                && final(core).frames_spec().frame(dst_frame).bound_key is None,
    {
        hide(CacheCore::well_formed);
        hide(replica_valid);
        hide(complete_receipts);
        let ghost dst_src_ev = dst_stream.source().source();
        let src_slice = self.owned_src_slice(src_frame);
        let dst_slice = self.owned_src_slice(dst_frame);
        let tracked mut src_perm = ReadPerm::Shared(src_cap);
        let tracked mut dst_tok = dst_tok;
        proof {
            lemma_core_wf_facts(&before_core);
            lemma_core_wf_facts(core);
            lemma_core_frames_separated(&before_core);
            reveal(PinnedHostSlab::well_formed);
            if self.owns_gpu(src_frame) {
                lemma_slab_frame_slot(
                    core,
                    self.gpu_tier,
                    self.gpu_first_frame,
                    self.gpu_num_frames,
                    self.gpu_buffer.space(),
                    src_frame,
                );
            } else {
                let h = self.pinned_host.unwrap();
                lemma_slab_frame_slot(
                    core,
                    h.tier,
                    h.first_frame,
                    h.num_frames,
                    h.reg.space(),
                    src_frame,
                );
            }
            if self.owns_gpu(dst_frame) {
                lemma_slab_frame_slot(
                    core,
                    self.gpu_tier,
                    self.gpu_first_frame,
                    self.gpu_num_frames,
                    self.gpu_buffer.space(),
                    dst_frame,
                );
            } else {
                let h = self.pinned_host.unwrap();
                lemma_slab_frame_slot(
                    core,
                    h.tier,
                    h.first_frame,
                    h.num_frames,
                    h.reg.space(),
                    dst_frame,
                );
            }
            assert(before_core.frames_spec().frame(src_frame).slot.loc
                != before_core.frames_spec().frame(dst_frame).slot.loc) by {
                if src_frame.0 < dst_frame.0 {
                    assert(before_core.frames_spec().frame(src_frame).slot.loc
                        != before_core.frames_spec().frame(dst_frame).slot.loc);
                } else {
                    assert(before_core.frames_spec().frame(dst_frame).slot.loc
                        != before_core.frames_spec().frame(src_frame).slot.loc);
                }
            }
            assert(core.disjoint_from_published(ISet::empty().insert(dst_slice.slot_ref().loc)))
                by {
                assert forall|f: FrameId|
                    f.0 < core.frames_spec().metas_spec().len() && (
                    #[trigger] core.frames_spec().meta(f)).state
                        == STATE_PUBLISHED implies !ISet::empty().insert(
                    dst_slice.slot_ref().loc,
                ).contains(core.frames_spec().frame(f).slot.loc) by {
                    assert(f != dst_frame);
                    assert(core.frames_spec().frame(f).slot == before_core.frames_spec().frame(
                        f,
                    ).slot) by {
                        reveal(FrameTable::same_layout);
                    }
                    if f.0 < dst_frame.0 {
                        assert(before_core.frames_spec().frame(f).slot.loc
                            != before_core.frames_spec().frame(dst_frame).slot.loc);
                    } else {
                        assert(before_core.frames_spec().frame(dst_frame).slot.loc
                            != before_core.frames_spec().frame(f).slot.loc);
                    }
                }
            }
            assert(src_slice.slot_ref().sub_len == dst_slice.slot_ref().sub_len) by {
                reveal(CacheCore::well_formed);
            }
        }
        let copy_res = Self::enqueue_on_caller_stream(
            dst_stream,
            core,
            Tracked(instance),
            dst_timeline,
            &dst_slice,
            &src_slice,
            Tracked(&mut src_perm),
            Tracked(&mut dst_tok),
            Ghost(self.timeline.stream),
        );
        let tracked src_cap = src_perm.into_shared();
        match copy_res {
            Err(e) => {
                core.release_local_lease(
                    lease,
                    Tracked(src_cap),
                    Ticket::NONE,
                    Tracked(instance),
                ).unwrap();
                proof {
                    assert(core.timelines_spec().valid_ticket(old_dst_lw)) by {
                        reveal(CacheCore::well_formed);
                        assert(before_core.frames_spec().valid_frame(
                            dst_frame,
                            before_core.kernel_view(),
                        ));
                        assert(before_core.frames_spec().meta(dst_frame).ticket(4) == old_dst_lw);
                    }
                }
                core.park_in_flight_write(dst_frame, Tracked(dst_tok), old_dst_lw);
                let _ = core.unseal_transient_to_mut(dst_frame);
                proof {
                    self.lemma_copy_mut_finish_transition(
                        &before_core,
                        core,
                        src_frame,
                        dst_frame,
                        dst_timeline,
                        dst_src_ev,
                        None,
                        lease.slot_spec(),
                    );
                }
                Err(e)
            },
            Ok((ev, ticket)) => {
                proof {
                    assert(src_cap.frontier().readers =~= ISet::empty().insert(ev@));
                    lemma_returned_reads_by_ticket(core, src_frame, src_cap, ticket);
                    assert(core.timelines_spec().ticket_covers(ticket, ev@));
                }
                core.release_local_lease(
                    lease,
                    Tracked(src_cap),
                    ticket,
                    Tracked(instance),
                ).unwrap();
                core.park_in_flight_write(dst_frame, Tracked(dst_tok), ticket);
                proof {
                    assert(core.ledger_spec()@.submitted.dom()
                        =~= before_core.ledger_spec()@.submitted.dom().insert(ev@));
                    self.lemma_copy_mut_finish_transition(
                        &before_core,
                        core,
                        src_frame,
                        dst_frame,
                        dst_timeline,
                        dst_src_ev,
                        Some((ev@, ticket.sequence())),
                        lease.slot_spec(),
                    );
                }
                Ok((ticket, ev))
            },
        }
    }

    /// Asynchronously copy `src_frame` (`Published`, retired `Sealing`, or retired `Mutable`)
    /// into an idle `STATE_MUTABLE` `dst_frame` on caller `dst_stream` (`Dram <-> Gpu` or
    /// `Gpu -> Gpu`), transitioning `dst_frame` into transient `STATE_SEALING` without
    /// modifying `Catalog` or burning a `VersionId`.
    pub fn copy_into_mut_gpu(
        &self,
        core: &mut CacheCore,
        Tracked(instance): Tracked<&TransferInstance>,
        Tracked(shares): Tracked<&mut ShareSource>,
        src_frame: FrameId,
        dst_frame: FrameId,
        dst_stream: &mut CudaStream,
        dst_timeline: TimelineId,
    ) -> (r: BackendResult<(Ticket, Ghost<TransferEvent>)>)
        requires
            old(core).well_formed(),
            self.well_formed(old(core)),
            caller_stream_valid(
                *old(dst_stream),
                old(core),
                dst_timeline,
                self.timeline_spec().stream_spec(),
            ),
            dst_timeline != self.timeline_spec().timeline_id_spec(),
            instance.id() == old(core).instance_id(),
            old(shares).well_formed(),
            old(shares).id() == old(core).instance_id(),
            old(shares).node() == old(core).node(),
        ensures
            final(core).well_formed(),
            self.well_formed(final(core)),
            caller_stream_valid(
                *final(dst_stream),
                final(core),
                dst_timeline,
                self.timeline_spec().stream_spec(),
            ),
            final(dst_stream).source().source() == old(dst_stream).source().source(),
            final(shares).well_formed(),
            final(shares).id() == old(shares).id(),
            final(shares).node() == old(shares).node(),
            final(core).node_id_spec() == old(core).node_id_spec(),
            final(core).tiers_spec() == old(core).tiers_spec(),
            final(core).spec_spec() == old(core).spec_spec(),
            final(core).version_registry_spec() == old(core).version_registry_spec(),
            final(core).frames_spec().versions_spec()@ == old(core).frames_spec().versions_spec()@,
            core_transition(
                old(core),
                final(core),
                CoreFootprint {
                    touched_in_flight_frames: ISet::empty().insert(dst_frame).insert(src_frame),
                    written_in_flight_frames: ISet::empty().insert(dst_frame),
                    ..CoreFootprint::preserve_all(
                        Some(dst_timeline),
                        Some(old(dst_stream).source().source()),
                    )
                },
            ),
            r matches Ok((ticket, _)) ==> ticket != Ticket::NONE && ticket.timeline_id()
                == dst_timeline && final(core).frames_spec().meta(dst_frame).state == STATE_SEALING
                && final(core).frames_spec().frame(dst_frame).bound_key is None,
    {
        hide(CacheCore::well_formed);
        hide(replica_valid);
        hide(complete_receipts);
        let ghost before_core = *core;
        let ghost dst_src_ev = dst_stream.source().source();
        let ghost fp_full = CoreFootprint {
            touched_in_flight_frames: ISet::empty().insert(dst_frame).insert(src_frame),
            written_in_flight_frames: ISet::empty().insert(dst_frame),
            ..CoreFootprint::preserve_all(Some(dst_timeline), Some(dst_src_ev))
        };
        let src_is_gpu = self.owns_gpu_frame(src_frame);
        let src_is_pinned = self.owns_pinned_host_frame(src_frame);
        let dst_is_gpu = self.owns_gpu_frame(dst_frame);
        let dst_is_pinned = self.owns_pinned_host_frame(dst_frame);
        if src_frame.0 == dst_frame.0 || (!src_is_gpu && !src_is_pinned) || (!dst_is_gpu
            && !dst_is_pinned) || (src_is_pinned && dst_is_pinned) {
            proof {
                lemma_core_transition_refl(core, fp_full);
            }
            return Err(CoreError::UnsupportedTier);
        }
        proof {
            lemma_core_wf_facts(core);
        }
        let Some(dst_meta) = core.frame_meta(dst_frame) else {
            proof {
                lemma_core_transition_refl(core, fp_full);
            }
            return Err(CoreError::InvalidArgument);
        };
        if dst_meta.state != STATE_MUTABLE || (dst_meta.flags & (FLAG_IN_READY_QUEUE | FLAG_RESERVED
            | FLAG_TOKEN_CHECKED_OUT | FLAG_READ_OVERFLOW)) != 0 || dst_meta.active_local_reads != 0
            || !core.timelines().is_retired(dst_meta.last_write_ticket)
            || !core.timelines().is_retired(dst_meta.inline_read_tickets[0])
            || !core.timelines().is_retired(dst_meta.inline_read_tickets[1])
            || !core.timelines().is_retired(dst_meta.inline_read_tickets[2])
            || !core.timelines().is_retired(dst_meta.inline_read_tickets[3]) {
            proof {
                lemma_core_transition_refl(core, fp_full);
            }
            return Err(CoreError::WouldConflict);
        }
        proof {
            let fl = dst_meta.flags;
            assert((fl & (2u8 | 4u8 | 8u8 | 1u8)) == 0u8 <==> ((fl & 2u8) == 0u8 && (fl & 4u8)
                == 0u8 && (fl & 8u8) == 0u8 && (fl & 1u8) == 0u8)) by (bit_vector);
        }
        let Some(src_meta) = core.frame_meta(src_frame) else {
            proof {
                lemma_core_transition_refl(core, fp_full);
            }
            return Err(CoreError::InvalidArgument);
        };
        let src_ok = if src_meta.state == STATE_PUBLISHED {
            true
        } else if src_meta.state == STATE_MUTABLE {
            core.timelines().is_retired(src_meta.last_write_ticket)
        } else if src_meta.state == STATE_SEALING {
            core.timelines().is_retired(src_meta.last_write_ticket) && (
            src_meta.last_write_ticket.is_none() || src_meta.last_write_ticket.timeline()
                != self.timeline.timeline_id)
        } else {
            false
        };
        if !src_ok {
            proof {
                lemma_core_transition_refl(core, fp_full);
            }
            return Err(CoreError::WouldConflict);
        }
        let (lease, Tracked(src_cap)) = if src_meta.state == STATE_PUBLISHED {
            match core.acquire_local_lease(src_frame, false, Tracked(shares), Tracked(instance)) {
                Ok((l, _, _, c)) => (l, c),
                Err(e) => {
                    proof {
                        lemma_core_transition_refl(core, fp_full);
                    }
                    return Err(e);
                },
            }
        } else if src_meta.state == STATE_SEALING {
            match core.attach_sealing_read(src_frame, false, Tracked(instance), Tracked(shares)) {
                Ok(pair) => pair,
                Err(e) => {
                    proof {
                        lemma_core_transition_refl(core, fp_full);
                    }
                    return Err(e);
                },
            }
        } else {
            match core.acquire_mut_read_lease(
                src_frame,
                false,
                Tracked(instance),
                Tracked(shares),
            ) {
                Ok(pair) => pair,
                Err(e) => {
                    proof {
                        lemma_core_transition_refl(core, fp_full);
                    }
                    return Err(e);
                },
            }
        };
        let ghost after_acq_core = *core;
        proof {
            lemma_core_wf_facts(core);
            reveal(PinnedHostSlab::well_formed);
            if src_meta.state != STATE_PUBLISHED {
                Self::lemma_copy_mut_src_admitted(&before_core, src_frame);
            }
            assert(read_admitted(src_cap.frontier(), core.citations()));
            assert(core.frames_spec().meta(dst_frame) == before_core.frames_spec().meta(dst_frame)
                && core.frames_spec().frame(dst_frame) == before_core.frames_spec().frame(
                dst_frame,
            )) by {
                reveal(FrameTable::preserves_in_flight);
            }
            Self::lemma_copy_mut_dst_admitted(core, dst_frame);
            lemma_slab_bound_same_directory(
                &before_core,
                core,
                self.gpu_tier,
                self.gpu_first_frame,
                self.gpu_num_frames,
                self.gpu_buffer.space(),
            );
            if let Some(ref h) = self.pinned_host {
                lemma_slab_bound_same_directory(
                    &before_core,
                    core,
                    h.tier,
                    h.first_frame,
                    h.num_frames,
                    h.reg.space(),
                );
            }
            if src_is_gpu {
                lemma_slab_frame_slot(
                    core,
                    self.gpu_tier,
                    self.gpu_first_frame,
                    self.gpu_num_frames,
                    self.gpu_buffer.space(),
                    src_frame,
                );
            } else {
                let h = self.pinned_host.unwrap();
                lemma_slab_frame_slot(
                    core,
                    h.tier,
                    h.first_frame,
                    h.num_frames,
                    h.reg.space(),
                    src_frame,
                );
            }
            if dst_is_gpu {
                lemma_slab_frame_slot(
                    core,
                    self.gpu_tier,
                    self.gpu_first_frame,
                    self.gpu_num_frames,
                    self.gpu_buffer.space(),
                    dst_frame,
                );
            } else {
                let h = self.pinned_host.unwrap();
                lemma_slab_frame_slot(
                    core,
                    h.tier,
                    h.first_frame,
                    h.num_frames,
                    h.reg.space(),
                    dst_frame,
                );
            }
        }
        let sp = self.frame_sync_point(src_frame);
        if let Err(e) = self.timeline.wait_sync_point(dst_stream, core, sp) {
            core.release_local_lease(
                lease,
                Tracked(src_cap),
                Ticket::NONE,
                Tracked(instance),
            ).unwrap();
            proof {
                self.lemma_copy_mut_finish_transition(
                    &before_core,
                    core,
                    src_frame,
                    dst_frame,
                    dst_timeline,
                    dst_src_ev,
                    None,
                    lease.slot_spec(),
                );
            }
            return Err(e);
        }
        let old_dst_lw = dst_meta.last_write_ticket;
        if let Err(e) = core.freeze_transient_to_sealing(dst_frame, Ticket::NONE) {
            core.release_local_lease(
                lease,
                Tracked(src_cap),
                Ticket::NONE,
                Tracked(instance),
            ).unwrap();
            proof {
                self.lemma_copy_mut_finish_transition(
                    &before_core,
                    core,
                    src_frame,
                    dst_frame,
                    dst_timeline,
                    dst_src_ev,
                    None,
                    lease.slot_spec(),
                );
            }
            return Err(e);
        }
        let Tracked(dst_tok) = match core.checkout_in_flight_token(dst_frame) {
            Ok(tok) => tok,
            Err(e) => {
                core.release_local_lease(
                    lease,
                    Tracked(src_cap),
                    Ticket::NONE,
                    Tracked(instance),
                ).unwrap();
                let _ = core.unseal_transient_to_mut(dst_frame);
                proof {
                    self.lemma_copy_mut_finish_transition(
                        &before_core,
                        core,
                        src_frame,
                        dst_frame,
                        dst_timeline,
                        dst_src_ev,
                        None,
                        lease.slot_spec(),
                    );
                }
                return Err(e);
            },
        };
        proof {
            lemma_slab_bound_same_directory(
                &before_core,
                core,
                self.gpu_tier,
                self.gpu_first_frame,
                self.gpu_num_frames,
                self.gpu_buffer.space(),
            );
            if let Some(ref h) = self.pinned_host {
                reveal(PinnedHostSlab::well_formed);
                lemma_slab_bound_same_directory(
                    &before_core,
                    core,
                    h.tier,
                    h.first_frame,
                    h.num_frames,
                    h.reg.space(),
                );
            }
            assert(core.frames_spec().frame(dst_frame).slot == before_core.frames_spec().frame(
                dst_frame,
            ).slot) by {
                reveal(FrameTable::same_layout);
            }
            assert(core.frames_spec().frame(src_frame).slot == before_core.frames_spec().frame(
                src_frame,
            ).slot) by {
                reveal(FrameTable::same_layout);
            }
        }
        self.copy_into_mut_gpu_enqueue(
            core,
            Tracked(instance),
            src_frame,
            dst_frame,
            dst_stream,
            dst_timeline,
            lease,
            Tracked(src_cap),
            Tracked(dst_tok),
            old_dst_lw,
            Ghost(before_core),
            Ghost(after_acq_core),
        )
    }
}

} // verus!
