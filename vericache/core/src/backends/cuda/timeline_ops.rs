use super::*;
#[cfg(verus_only)]
use foundation::tracked::{closure_from, EventInfo, Frontier};
use transfer::cuda::{self, CudaSlice};

verus! {

proof fn lemma_imap_union_submap<K, V>(a: IMap<K, V>, b: IMap<K, V>, c: IMap<K, V>)
    requires
        a.submap_of(c),
        b.submap_of(c),
    ensures
        a.union_prefer_right(b).submap_of(c),
        forall|k: K| #[trigger]
            a.dom().contains(k) ==> a.union_prefer_right(b).dom().contains(k)
                && a.union_prefer_right(b)[k] == a[k],
{
    broadcast use {vstd::imap::group_imap_lemmas, vstd::iset::group_iset_lemmas};

    let u = a.union_prefer_right(b);
    assert forall|k: K| #[trigger] a.dom().contains(k) implies u.dom().contains(k) && u[k]
        == a[k] by {
        assert(a.dom().contains(k) && c.dom().contains(k) ==> a[k] == c[k]);
        if b.dom().contains(k) {
            assert(b.dom().contains(k) && c.dom().contains(k) ==> b[k] == c[k]);
            assert(u[k] == b[k]);
        } else {
            assert(u[k] == a[k]);
        }
    }
    assert forall|k: K| #[trigger] u.dom().contains(k) implies c.dom().contains(k) && u[k]
        == c[k] by {
        if b.dom().contains(k) {
            assert(c.dom().contains(k) && b[k] == c[k]);
        } else {
            assert(a.dom().contains(k));
            assert(c.dom().contains(k) && a[k] == c[k]);
        }
    }
}

impl CudaTimeline {
    /// Enqueue an async `cuda::memcpy_async` on this timeline's stream, issue
    /// its FIFO ticket on `core`, and preserve `CudaTimeline::well_formed`.
    pub(crate) fn enqueue_memcpy(
        &mut self,
        core: &mut CacheCore,
        Tracked(instance): Tracked<&TransferInstance>,
        dst: &CudaSlice,
        src: &CudaSlice,
        Tracked(src_perm): Tracked<&mut ReadPerm>,
        Tracked(dst_tok): Tracked<&mut SlotToken>,
    ) -> (r: BackendResult<(Ghost<TransferEvent>, Ticket)>)
        requires
            old(core).well_formed(),
            old(self).well_formed(
                &old(core).timelines_spec(),
                old(core).node(),
                &old(core).ledger_spec()@,
            ),
            instance.id() == old(core).instance_id(),
            dst.well_formed(),
            src.well_formed(),
            dst.instance_id() == old(core).instance_id(),
            src.instance_id() == old(core).instance_id(),
            src.slot_ref().sub_len == dst.slot_ref().sub_len,
            src.slot_ref().loc.node == old(core).node(),
            dst.slot_ref().loc.node == old(core).node(),
            src.slot_ref().loc != dst.slot_ref().loc,
            old(src_perm).valid_cooperative(old(core).instance_id(), src.slot_ref().loc),
            slot_is_owned(*old(dst_tok), old(core).instance_id(), dst.slot_ref().loc),
            read_admitted(
                old(src_perm).frontier(),
                closure_from(
                    old(core).ledger_spec()@.submitted.map(),
                    old(self).stream.tail().union(old(core).citations()),
                ),
            ),
            write_admitted(
                slot_frontier(*old(dst_tok)),
                closure_from(
                    old(core).ledger_spec()@.submitted.map(),
                    old(self).stream.tail().union(old(core).citations()),
                ),
            ),
            old(core).disjoint_from_published(ISet::empty().insert(dst.slot_ref().loc)),
            src.slot_ref().loc.space.is_gpu() && dst.slot_ref().loc.space.is_gpu()
                && src.slot_ref().loc.space.gpu_device() != dst.slot_ref().loc.space.gpu_device()
                ==> (old(src_perm).frontier().last_writer matches Some(w) ==> !(
            w.source.is_rdma_qp())),
        ensures
            final(core).well_formed(),
            final(self).well_formed(
                &final(core).timelines_spec(),
                final(core).node(),
                &final(core).ledger_spec()@,
            ),
            final(self).timeline_id == old(self).timeline_id,
            final(self).device == old(self).device,
            final(self).stream.source().source() == old(self).stream.source().source(),
            final(self).event_ring == old(self).event_ring,
            final(core).node_id_spec() == old(core).node_id_spec(),
            final(core).tiers_spec() == old(core).tiers_spec(),
            final(core).frames_spec() == old(core).frames_spec(),
            final(core).catalog_spec() == old(core).catalog_spec(),
            final(core).spec_spec() == old(core).spec_spec(),
            final(core).version_seq_start_spec() == old(core).version_seq_start_spec(),
            final(core).next_version_seq_spec() == old(core).next_version_seq_spec(),
            final(core).version_seq_limit_spec() == old(core).version_seq_limit_spec(),
            final(core).active_leases_spec() == old(core).active_leases_spec(),
            final(core).free_lease_slots_spec() == old(core).free_lease_slots_spec(),
            final(core).lease_generation_spec() == old(core).lease_generation_spec(),
            final(core).version_registry_spec() == old(core).version_registry_spec(),
            final(core).timelines_spec().count_spec() == old(core).timelines_spec().count_spec(),
            final(core).timelines_spec().kinds_spec() == old(core).timelines_spec().kinds_spec(),
            final(core).timelines_spec().confirmed_seq_spec() == old(
                core,
            ).timelines_spec().confirmed_seq_spec(),
            final(core).ledger_spec()@.knows == old(core).ledger_spec()@.knows,
            final(core).ledger_spec()@.succeeded == old(core).ledger_spec()@.succeeded,
            final(core).ledger_spec()@.revoked == old(core).ledger_spec()@.revoked,
            match r {
                Err(_) => *final(core) == *old(core) && *final(self) == *old(self)
                    && *final(src_perm) == *old(src_perm) && *final(dst_tok) == *old(dst_tok),
                Ok((ev, ticket)) => {
                    let s = old(core).timelines_spec().next_seq_spec()[old(
                        self,
                    ).timeline_id as int];
                    &&& ev@ == old(self).stream.source().next_event()
                    &&& !old(core).ledger_spec()@.submitted.dom().contains(ev@)
                    &&& ticket != Ticket::NONE
                    &&& ticket.timeline_id() == old(self).timeline_id
                    &&& ticket.sequence() == s
                    &&& final(core).timelines_spec().issued(old(self).timeline_id, s)
                    &&& final(core).timelines_spec().events_spec()@ == old(
                        core,
                    ).timelines_spec().events_spec()@.insert((old(self).timeline_id, s), ev@)
                    &&& final(core).timelines_spec().events_spec()@[(old(self).timeline_id, s)]
                        == ev@
                    &&& final(core).timelines_spec().next_seq_spec()@ == old(
                        core,
                    ).timelines_spec().next_seq_spec()@.update(
                        old(self).timeline_id as int,
                        (s + 1) as u64,
                    )
                    &&& final(core).ledger_spec()@.submitted.instance_id() == old(
                        core,
                    ).ledger_spec()@.submitted.instance_id()
                    &&& final(core).ledger_spec()@.submitted.dom().contains(ev@)
                    &&& final(core).ledger_spec()@.submitted.map() == old(
                        core,
                    ).ledger_spec()@.submitted.map().insert(
                        ev@,
                        EventInfo {
                            access: copy_access(src.slot_ref(), dst.slot_ref()),
                            read_guards: old(src_perm).read_guards(),
                            effect: copy_effect(src.slot_ref(), dst.slot_ref()),
                            preds: closure_from(
                                old(core).ledger_spec()@.submitted.map(),
                                old(self).stream.tail().union(old(core).citations()),
                            ),
                        },
                    )
                    &&& final(core).ledger_spec()@.submitted.map()[ev@].preds.subset_of(
                        old(core).ledger_spec()@.submitted.dom(),
                    )
                    &&& old(core).ledger_spec()@.submitted.map().submap_of(
                        final(core).ledger_spec()@.submitted.map(),
                    )
                    &&& final(self).stream.tail() == ISet::empty().insert(ev@)
                    &&& final(src_perm).advanced_read(*old(src_perm), ev@)
                    &&& slot_owned(
                        *final(dst_tok),
                        old(core).instance_id(),
                        dst.slot_ref().loc,
                        Frontier { last_writer: Some(ev@), readers: ISet::empty() },
                    )
                    &&& final(core).kernel_view().extends(old(core).kernel_view())
                },
            },
    {
        hide(CacheCore::well_formed);
        hide(replica_valid);
        hide(complete_receipts);
        let t = self.timeline_id;
        proof {
            lemma_core_wf_facts(core);
        }
        if core.timelines().next_sequences()[t as usize] > MAX_TICKET_SEQ {
            return Err(CoreError::SequenceExhausted);
        }
        let ghost before_core = *core;
        let ghost before_stream = self.stream;
        let ghost cited = core.citations();
        proof {
            lemma_cuda_memcpy_admitted(before_stream, *src_perm, *dst_tok, &before_core);
        }
        let copy_res = {
            let tracked ledger_ref = core.borrow_ledger_mut();
            cuda::memcpy_async(
                &mut self.stream,
                Tracked(instance),
                dst,
                src,
                Tracked(src_perm),
                Tracked(dst_tok),
                Tracked(&mut ledger_ref.submitted),
                Tracked(&ledger_ref.knows),
                Ghost(cited),
            )
        };
        let (ev, receipt) = match copy_res {
            Ok(pair) => pair,
            Err(e) => {
                proof {
                    assert(*core == before_core);
                }
                return Err(cuda_error(e));
            },
        };
        proof {
            lemma_cuda_memcpy_receipt_wf(
                before_stream,
                self.stream,
                &before_core,
                dst.slot_ref(),
                src.slot_ref(),
                ev@,
                receipt@,
            );
            lemma_core_wf_same_submitted_map(&before_core, core);
        }
        let ticket = core.issue_ticket(t, receipt).unwrap();
        proof {
            lemma_cuda_timeline_after_memcpy(
                before_stream,
                self.stream,
                self.event_ring@,
                &before_core,
                core,
                t,
                self.device,
                ev@,
                receipt@,
            );
        }
        Ok((ev, ticket))
    }

    /// Block until all work previously enqueued on this CUDA stream completes
    /// on the device, advancing `core.timelines_spec().confirmed_seq_spec()[self.timeline_id]`
    /// to `next_seq - 1`.
    pub fn synchronize(
        &self,
        core: &mut CacheCore,
        Tracked(instance): Tracked<&TransferInstance>,
    ) -> (r: BackendResult<()>)
        requires
            old(core).well_formed(),
            self.well_formed(
                &old(core).timelines_spec(),
                old(core).node(),
                &old(core).ledger_spec()@,
            ),
            instance.id() == old(core).instance_id(),
        ensures
            final(core).well_formed(),
            self.well_formed(
                &final(core).timelines_spec(),
                final(core).node(),
                &final(core).ledger_spec()@,
            ),
            final(core).node_id_spec() == old(core).node_id_spec(),
            final(core).tiers_spec() == old(core).tiers_spec(),
            final(core).frames_spec() == old(core).frames_spec(),
            final(core).catalog_spec() == old(core).catalog_spec(),
            final(core).spec_spec() == old(core).spec_spec(),
            final(core).version_seq_start_spec() == old(core).version_seq_start_spec(),
            final(core).next_version_seq_spec() == old(core).next_version_seq_spec(),
            final(core).version_seq_limit_spec() == old(core).version_seq_limit_spec(),
            final(core).active_leases_spec() == old(core).active_leases_spec(),
            final(core).free_lease_slots_spec() == old(core).free_lease_slots_spec(),
            final(core).lease_generation_spec() == old(core).lease_generation_spec(),
            final(core).version_registry_spec() == old(core).version_registry_spec(),
            final(core).timelines_spec().count_spec() == old(core).timelines_spec().count_spec(),
            final(core).timelines_spec().kinds_spec() == old(core).timelines_spec().kinds_spec(),
            final(core).timelines_spec().events_spec() == old(core).timelines_spec().events_spec(),
            final(core).timelines_spec().next_seq_spec() == old(
                core,
            ).timelines_spec().next_seq_spec(),
            forall|u: TimelineId|
                u < old(core).timelines_spec().count_spec() && u != self.timeline_id_spec()
                    ==> #[trigger] final(core).timelines_spec().confirmed_seq_spec()[u as int]
                    == old(core).timelines_spec().confirmed_seq_spec()[u as int],
            final(core).ledger_spec()@.submitted == old(core).ledger_spec()@.submitted,
            final(core).ledger_spec()@.succeeded == old(core).ledger_spec()@.succeeded,
            final(core).ledger_spec()@.revoked == old(core).ledger_spec()@.revoked,
            old(core).ledger_spec()@.knows.set().subset_of(final(core).ledger_spec()@.knows.set()),
            final(core).kernel_view().extends(old(core).kernel_view()),
            r.is_ok()
                ==> final(core).timelines_spec().confirmed_seq_spec()[self.timeline_id_spec() as int]
                == old(core).timelines_spec().next_seq_spec()[self.timeline_id_spec() as int] - 1,
    {
        hide(CacheCore::well_formed);
        hide(replica_valid);
        hide(complete_receipts);
        let t = self.timeline_id;
        let ghost before_core = *core;
        let ghost node = core.node();
        proof {
            lemma_core_wf_facts(core);
        }
        let Tracked(k) = match cuda::stream_synchronize(&self.stream, Tracked(instance)) {
            Ok(w) => w,
            Err(e) => {
                proof {
                    lemma_cuda_extends_refl(core);
                }
                return Err(cuda_error(e));
            },
        };
        let target = core.timelines().next_sequences()[t as usize] - 1;
        proof {
            assert forall|s: u64| 1 <= s <= target implies core.timelines_spec().observed(
                t,
                s,
                node,
                k,
            ) by {
                assert(self.closure().contains(core.timelines_spec().events_spec()@[(t, s)]));
                assert(k.set().contains((node, core.timelines_spec().events_spec()@[(t, s)])));
            }
        }
        core.mark_timeline_complete(t, target, Tracked(k));
        proof {
            lemma_cuda_timeline_preserved(self, &before_core, core);
        }
        Ok(())
    }

    /// Order subsequent work on this backend's CUDA stream after `event`.
    pub(crate) fn wait_event(&mut self, core: &CacheCore, event: &cuda::CudaEvent) -> (r:
        BackendResult<()>)
        requires
            core.well_formed(),
            old(self).well_formed(&core.timelines_spec(), core.node(), &core.ledger_spec()@),
            event.well_formed(),
            event.observer() == core.node(),
            event.infos().instance_id() == core.instance_id(),
            event.infos().map().submap_of(core.ledger_spec()@.submitted.map()),
            event.recorded().subset_of(event.infos().dom()),
        ensures
            final(self).well_formed(&core.timelines_spec(), core.node(), &core.ledger_spec()@),
            final(self).timeline_id == old(self).timeline_id,
            final(self).device == old(self).device,
            final(self).stream.source().source() == old(self).stream.source().source(),
            final(self).event_ring == old(self).event_ring,
            r.is_err() ==> *final(self) == *old(self),
    {
        hide(CacheCore::well_formed);
        hide(replica_valid);
        hide(complete_receipts);
        let ghost before_stream = self.stream;
        match cuda::stream_wait_event(&mut self.stream, event) {
            Ok(()) => {
                proof {
                    broadcast use {vstd::imap::group_imap_lemmas, vstd::iset::group_iset_lemmas};

                    lemma_core_wf_facts(core);
                    let t = self.timeline_id;
                    let old_m = before_stream.infos().map();
                    let new_m = self.stream.infos().map();
                    let ev_m = event.infos().map();
                    let led_m = core.ledger_spec()@.submitted.map();
                    assert(old_m.submap_of(led_m));
                    assert(ev_m.submap_of(led_m));
                    lemma_imap_union_submap(old_m, ev_m, led_m);
                    assert(new_m == old_m.union_prefer_right(ev_m));
                    assert(new_m.submap_of(led_m));
                    assert(self.stream.tail().subset_of(new_m.dom()));
                    assert(core.timelines_spec().prefix_in(
                        t,
                        (core.timelines_spec().next_seq_spec()[t as int] - 1) as u64,
                        self.closure(),
                    )) by {
                        assert(core.timelines_spec().prefix_in(
                            t,
                            (core.timelines_spec().next_seq_spec()[t as int] - 1) as u64,
                            closure_from(old_m, before_stream.tail()),
                        ));
                        assert forall|s: u64|
                            1 <= s <= (core.timelines_spec().next_seq_spec()[t as int]
                                - 1) as u64 implies self.closure().contains(
                            #[trigger] core.timelines_spec().events_spec()@[(t, s)],
                        ) by {
                            let e = core.timelines_spec().events_spec()@[(t, s)];
                            assert(closure_from(old_m, before_stream.tail()).contains(e));
                            if before_stream.tail().contains(e) {
                                assert(self.stream.tail().contains(e));
                            } else {
                                let w = choose|w: TransferEvent|
                                    before_stream.tail().contains(w) && (
                                    #[trigger] old_m[w]).preds.contains(e);
                                assert(old_m.dom().contains(w));
                                assert(self.stream.tail().contains(w));
                                assert(new_m[w] == old_m[w]);
                                assert(new_m[w].preds.contains(e));
                            }
                        }
                    }
                }
                Ok(())
            },
            Err(e) => Err(cuda_error(e)),
        }
    }
}

} // verus!
