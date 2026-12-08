use super::*;

verus! {

broadcast use {
    vstd::map::group_map_lemmas,
    vstd::imap::group_imap_lemmas,
    vstd::iset::group_iset_lemmas,
};

impl FrameTable {
    fn bind_sealing(
        &mut self,
        f: FrameId,
        key_opt: Option<ObjectKey>,
        version_opt: Option<VersionId>,
        Ghost(v): Ghost<KernelView>,
    )
        requires
            old(self).consistent(v),
            f.0 < old(self).metas.len(),
            old(self).meta(f).available(),
            !old(self).meta(f).queued(),
            key_opt.is_some() == version_opt.is_some(),
            version_opt matches Some(version) ==> version.well_formed() && version
                != VersionId::NONE,
            old(self).meta(f).state != STATE_DRAINING || !old(self).draining_queue[old(self).frame(
                f,
            ).tier.index() as int]@.contains(f),
        ensures
            final(self).preserves_in_flight(old(self), None),
            final(self).same_directory(old(self)),
            final(self).same_other_pins(old(self), None),
            final(self).frame(f).token == old(self).frame(f).token,
            final(self).meta(f).flags == old(self).meta(f).flags,
            final(self).meta(f).active_local_reads == old(self).meta(f).active_local_reads,
            final(self).meta(f).active_fenced_leases == old(self).meta(f).active_fenced_leases,
            final(self).meta(f).last_write_ticket == old(self).meta(f).last_write_ticket,
            final(self).meta(f).inline_read_tickets == old(self).meta(f).inline_read_tickets,
            final(self).consistent(v),
            final(self).meta(f).state == STATE_SEALING,
            final(self).frame(f).bound_key == key_opt,
            final(self).frame(f).bound_version == version_opt,
            final(self).frame(f).slot == old(self).frame(f).slot,
    {
        let index = f.0 as usize;
        assert(self.valid_frame(f, v));
        self.metas[index].state = STATE_SEALING;
        self.metas[index].version_packed = match version_opt {
            Some(ver) => ver.pack(),
            None => 0,
        };
        if let Some(key) = key_opt {
            self.bindings[index].0 = key;
        }
        proof {
            let tracked g = self.ghosts.borrow_mut().tracked_borrow_mut(f.0 as nat);
            g.cert = None;
            g.bound_key = key_opt;
            g.bound_version = version_opt;
        }
        proof {
            assert(self.ghosts_spec()@.dom() =~= old(self).ghosts_spec()@.dom());
            self.preserve_coverage(*old(self), f, v);
            self.queues_unchanged_off_frame(*old(self), f, v);
            self.restore_frame(*old(self), f, v);
        }
    }

    fn bind_mutable(&mut self, f: FrameId, Ghost(v): Ghost<KernelView>)
        requires
            old(self).consistent(v),
            f.0 < old(self).metas.len(),
            old(self).meta(f).available(),
            !old(self).meta(f).queued(),
            old(self).meta(f).state != STATE_DRAINING || !old(self).draining_queue[old(self).frame(
                f,
            ).tier.index() as int]@.contains(f),
        ensures
            final(self).preserves_in_flight(old(self), None),
            final(self).same_directory(old(self)),
            final(self).same_other_pins(old(self), None),
            final(self).frame(f).token == old(self).frame(f).token,
            final(self).meta(f).flags == old(self).meta(f).flags,
            final(self).meta(f).active_local_reads == old(self).meta(f).active_local_reads,
            final(self).meta(f).active_fenced_leases == old(self).meta(f).active_fenced_leases,
            final(self).meta(f).last_write_ticket == old(self).meta(f).last_write_ticket,
            final(self).meta(f).inline_read_tickets == old(self).meta(f).inline_read_tickets,
            final(self).consistent(v),
            final(self).meta(f).state == STATE_MUTABLE,
            final(self).frame(f).bound_key is None,
            final(self).frame(f).bound_version is None,
            final(self).frame(f).slot == old(self).frame(f).slot,
    {
        let index = f.0 as usize;
        assert(self.valid_frame(f, v));
        self.metas[index].state = STATE_MUTABLE;
        self.metas[index].version_packed = 0;
        proof {
            let tracked g = self.ghosts.borrow_mut().tracked_borrow_mut(f.0 as nat);
            g.cert = None;
            g.bound_key = None;
            g.bound_version = None;
        }
        proof {
            assert(self.ghosts_spec()@.dom() =~= old(self).ghosts_spec()@.dom());
            self.preserve_coverage(*old(self), f, v);
            self.queues_unchanged_off_frame(*old(self), f, v);
            self.restore_frame(*old(self), f, v);
        }
    }

    fn remove_draining(&mut self, t: usize, index: usize, Ghost(v): Ghost<KernelView>) -> (f:
        FrameId)
        requires
            old(self).consistent(v),
            t < old(self).num_tiers,
            index < old(self).draining_queue[t as int].len(),
        ensures
            final(self).preserves_in_flight(old(self), None),
            final(self).same_directory(old(self)),
            final(self).same_other_pins(old(self), None),
            final(self).consistent(v),
            final(self).metas == old(self).metas,
            final(self).ghosts == old(self).ghosts,
            final(self).ready_queue == old(self).ready_queue,
            f == old(self).draining_queue[t as int][index as int],
            !final(self).draining_queue[t as int]@.contains(f),
            final(self).draining_queue[t as int].len() + 1 == old(
                self,
            ).draining_queue[t as int].len(),
    {
        let ghost prior = self.draining_queue[t as int]@;
        assert(self.tier_queues(t as int, &v.timelines));
        let f = self.draining_queue[t].swap_remove(index);
        let ghost after = self.draining_queue[t as int]@;
        assert forall|i: int| 0 <= i < after.len() implies #[trigger] after[i] == prior[if i
            == index {
            prior.len() - 1
        } else {
            i
        }] by {}
        assert forall|i: int, j: int|
            0 <= i < after.len() && 0 <= j < after.len() && i != j implies (#[trigger] after[i])
            != (#[trigger] after[j]) by {
            let a = if i == index {
                prior.len() - 1
            } else {
                i
            };
            let b = if j == index {
                prior.len() - 1
            } else {
                j
            };
            assert(prior[a] != prior[b]);
        }
        assert forall|u: int| 0 <= u < self.num_tiers implies #[trigger] self.tier_queues(
            u,
            &v.timelines,
        ) by {
            assert(old(self).tier_queues(u, &v.timelines));
        }
        proof {
            self.prove_valid_frames_unchanged(
                *old(self),
                None,
                v.id(),
                v.node,
                &v.timelines,
                &v.ledger,
            );
        }
        f
    }

    pub(super) fn return_to_ready(&mut self, f: FrameId, t: usize, Ghost(v): Ghost<KernelView>)
        requires
            old(self).consistent(v),
            f.0 < old(self).metas.len(),
            old(self).frame(f).tier.index() == t,
            t < old(self).num_tiers,
            old(self).meta(f).state == STATE_MUTABLE || old(self).meta(f).state == STATE_SEALING
                || old(self).meta(f).state == STATE_DRAINING,
            !old(self).meta(f).reserved(),
            !old(self).meta(f).token_checked_out(),
            !old(self).draining_queue[t as int]@.contains(f),
            old(self).frame(f).writable(v.id(), v.node, &v.ledger, ISet::empty()),
            v.timelines.retired(old(self).meta(f).last_write_ticket),
        ensures
            final(self).preserves_in_flight(old(self), Some(f)),
            final(self).same_directory(old(self)),
            final(self).same_other_pins(old(self), None),
            final(self).consistent(v),
            final(self).meta(f).state == STATE_EMPTY,
            final(self).meta(f).queued(),
            !final(self).meta(f).reserved(),
            !final(self).meta(f).token_checked_out(),
            final(self).frame(f).token == old(self).frame(f).token,
            final(self).ready_queue[t as int]@ == old(self).ready_queue[t as int]@.push(f),
            final(self).draining_queue == old(self).draining_queue,
    {
        assert(old(self).valid_frame(f, v));
        let last = self.metas[f.0 as usize].last_write_ticket;
        let mut m = FrameSyncMeta::empty();
        m.last_write_ticket = last;
        self.metas.set(f.0 as usize, m);
        self.overflow_seqs.set(f.0 as usize, Vec::new());
        self.ready_queue[t].push(f);
        proof {
            let tracked g = self.ghosts.borrow_mut().tracked_borrow_mut(f.0 as nat);
            g.bound_key = None;
            g.bound_version = None;
            g.cert = None;
        }
        assert(self.ghosts_spec()@.dom() =~= old(self).ghosts_spec()@.dom());
        assert(2u8 & 2u8 != 0u8 && 2u8 & 1u8 == 0u8 && 2u8 & 4u8 == 0u8 && 2u8 & 8u8 == 0u8)
            by (bit_vector);
        assert(self.frame(f).frontier() == old(self).frame(f).frontier());
        assert(m.valid_tickets(&v.timelines)) by {
            assert(old(self).meta(f).ticket(4) == last);
        }
        assert(self.frame(f).frontier().readers.subset_of(v.ledger.citations(v.node))) by {
            assert(old(self).frame(f).frontier().readers.subset_of(
                v.ledger.citations(v.node).union(ISet::empty()),
            ));
        }
        assert(self.frame(f).covered(m, self.ovf(f), &v.timelines, v.node, &v.ledger));
        assert(self.valid_frame(f, v));
        assert forall|u: int| 0 <= u < self.num_tiers implies #[trigger] self.tier_queues(
            u,
            &v.timelines,
        ) by {
            assert(old(self).tier_queues(u, &v.timelines));
        }
        proof {
            self.restore_frame(*old(self), f, v);
        }
    }

    fn set_cursor(&mut self, t: usize, i: usize, Ghost(v): Ghost<KernelView>)
        requires
            t < old(self).num_tiers,
            old(self).consistent(v),
        ensures
            final(self).preserves_in_flight(old(self), None),
            final(self).same_directory(old(self)),
            final(self).same_other_pins(old(self), None),
            final(self).consistent(v),
            final(self).ready_queue == old(self).ready_queue,
            final(self).draining_queue == old(self).draining_queue,
    {
        self.draining_cursor[t] = i;
        assert forall|u: int| 0 <= u < self.num_tiers implies #[trigger] self.tier_queues(
            u,
            &v.timelines,
        ) by {
            assert(old(self).tier_queues(u, &v.timelines));
        }
        proof {
            self.prove_valid_frames_unchanged(
                *old(self),
                None,
                v.id(),
                v.node,
                &v.timelines,
                &v.ledger,
            );
        }
    }

    pub(crate) fn alloc_ready_frame(&mut self, tier: TierId, Ghost(v): Ghost<KernelView>) -> (r:
        Option<FrameId>)
        requires
            old(self).consistent(v),
            tier.valid(old(self).num_tiers),
        ensures
            final(self).preserves_in_flight(old(self), None),
            final(self).same_directory(old(self)),
            final(self).same_other_pins(old(self), None),
            final(self).consistent(v),
            final(self).ghosts == old(self).ghosts,
            r matches Some(f) ==> old(self).meta(f).state == STATE_EMPTY,
            r.is_none() ==> *final(self) == *old(self),
            r matches Some(f) ==> !old(self).meta(f).reserved() && !final(self).meta(f).overflow()
                && !final(self).meta(f).reserved() && !final(self).meta(f).token_checked_out()
                && forall|j: int|
                0 <= j < 4 ==> #[trigger] final(self).meta(f).inline_read_tickets[j]
                    == Ticket::NONE,
            r.is_none() == (old(self).ready_queue[tier.index() as int].len() == 0),
            r matches Some(f) ==> f.0 < final(self).metas.len() && f == old(
                self,
            ).ready_queue[tier.index() as int]@.last() && final(self).meta(f).state == STATE_EMPTY
                && !final(self).meta(f).queued() && final(self).meta(f).reusable(
                final(self).ovf(f),
                &v.timelines,
            ) && final(self).frame(f).tier == tier,
    {
        let t = tier.as_index();
        assert(self.tier_queues(t as int, &v.timelines));
        if self.ready_queue[t].is_empty() {
            return None;
        }
        let f = self.ready_queue[t].pop().unwrap();
        let ghost idx = old(self).ready_queue[t as int].len() - 1;
        assert(old(self).ready_queue[t as int][idx] == f);
        assert(old(self).valid_frame(f, v));
        assert(self.frame(f).tier == tier);
        let m = &mut self.metas[f.0 as usize];
        let flags = m.flags;
        m.flags = flags & !FLAG_IN_READY_QUEUE;
        assert((flags & !2u8) & 2u8 == 0u8 && ((flags & !2u8) & 1u8) == (flags & 1u8) && ((flags
            & !2u8) & 4u8) == (flags & 4u8) && ((flags & !2u8) & 8u8) == (flags & 8u8))
            by (bit_vector);
        proof {
            self.preserve_coverage(*old(self), f, v);
        }
        assert(self.valid_frame(f, v));
        assert forall|u: int| 0 <= u < self.num_tiers implies #[trigger] self.tier_queues(
            u,
            &v.timelines,
        ) by {
            assert(old(self).tier_queues(u, &v.timelines));
            assert forall|i: int| 0 <= i < self.ready_queue[u].len() implies (
            #[trigger] self.ready_queue[u][i]) != f by {
                assert(old(self).ready_queue[u][i] == self.ready_queue[u][i]);
            }
        }
        proof {
            self.restore_frame(*old(self), f, v);
        }
        Some(f)
    }

    pub(crate) fn begin_mut(
        &mut self,
        f: FrameId,
        table: &TimelineTable,
        Ghost(v): Ghost<KernelView>,
    ) -> (r: Result<(), CoreError>)
        requires
            old(self).consistent(v),
            *table == v.timelines,
        ensures
            final(self).preserves_in_flight(old(self), None),
            final(self).same_directory(old(self)),
            final(self).same_other_pins(old(self), None),
            final(self).frame(f).token == old(self).frame(f).token,
            final(self).meta(f).flags == old(self).meta(f).flags,
            final(self).meta(f).active_local_reads == old(self).meta(f).active_local_reads,
            final(self).meta(f).active_fenced_leases == old(self).meta(f).active_fenced_leases,
            final(self).meta(f).last_write_ticket == old(self).meta(f).last_write_ticket,
            final(self).meta(f).inline_read_tickets == old(self).meta(f).inline_read_tickets,
            f.0 < old(self).metas.len() && old(self).meta(f).state == STATE_EMPTY && !old(
                self,
            ).meta(f).queued() && !old(self).meta(f).reserved() && old(self).meta(f).reusable(
                old(self).ovf(f),
                table,
            ) ==> r.is_ok(),
            final(self).consistent(v),
            r.is_err() ==> *final(self) == *old(self),
            r.is_ok() ==> final(self).meta(f).state == STATE_MUTABLE && final(self).frame(
                f,
            ).bound_key is None && final(self).frame(f).bound_version is None,
    {
        if f.0 as usize >= self.metas.len() {
            return Err(CoreError::InvalidArgument);
        }
        let index = f.0 as usize;
        let flags = self.metas[index].flags;
        assert((flags & (2u8 | 4u8)) == 0u8 <==> ((flags & 2u8) == 0u8 && (flags & 4u8) == 0u8))
            by (bit_vector);
        if self.metas[index].state != STATE_EMPTY || (flags & (FLAG_IN_READY_QUEUE | FLAG_RESERVED))
            != 0 {
            return Err(CoreError::WouldConflict);
        }
        assert(self.valid_frame(f, v));
        if !self.is_reusable_observed(table, f) {
            return Err(CoreError::WouldConflict);
        }
        self.bind_mutable(f, Ghost(v));
        Ok(())
    }

    pub(crate) fn alloc_mut_frame(
        &mut self,
        tier: TierId,
        table: &TimelineTable,
        Ghost(v): Ghost<KernelView>,
    ) -> (r: Result<FrameId, CoreError>)
        requires
            old(self).consistent(v),
            v.timelines == *table,
            tier.valid(old(self).num_tiers),
        ensures
            final(self).consistent(v),
            final(self).preserves_in_flight(old(self), None),
            final(self).same_directory(old(self)),
            final(self).same_other_pins(old(self), None),
            r matches Err(_) ==> *final(self) == *old(self),
            r matches Ok(f) ==> {
                let g = final(self).frame(f);
                let m = final(self).meta(f);
                &&& old(self).meta(f).state == STATE_EMPTY
                &&& !old(self).meta(f).reserved()
                &&& f.0 < final(self).metas.len() && m.state == STATE_MUTABLE && g.tier == tier
                &&& g.bound_key is None && g.bound_version is None && !m.queued() && !m.reserved()
                &&& !m.token_checked_out() && m.active_local_reads == 0 && m.active_fenced_leases
                    == 0
                &&& g.token is Some
                &&& g.writable(v.id(), v.node, &v.ledger, ISet::empty())
                &&& !m.overflow() && forall|i: int|
                    0 <= i < 5 ==> table.retired(#[trigger] m.ticket(i))
            },
    {
        let Some(f) = self.alloc_ready_frame(tier, Ghost(v)) else {
            return Err(CoreError::CapacityExhausted);
        };
        let ghost allocated = *self;
        proof {
            self.lemma_observed_reusable_admits_any_write(f, table, v.node, &v.ledger);
        }
        self.begin_mut(f, table, Ghost(v)).unwrap();
        assert forall|i: int| 0 <= i < 5 implies table.retired(
            #[trigger] self.meta(f).ticket(i),
        ) by {
            if i < 4 {
                assert(table.retired(allocated.meta(f).inline_read_tickets[i]));
            } else {
                assert(table.retired(allocated.meta(f).last_write_ticket));
            }
        }
        Ok(f)
    }

    /// Freeze an idle `STATE_MUTABLE` frame (parked or checked-out) into `STATE_SEALING`.
    pub(crate) fn freeze_to_sealing(
        &mut self,
        f: FrameId,
        key_opt: Option<ObjectKey>,
        version_opt: Option<VersionId>,
        write_ticket: Ticket,
        Ghost(v): Ghost<KernelView>,
    ) -> (r: Result<(), CoreError>)
        requires
            old(self).consistent(v),
            key_opt.is_some() == version_opt.is_some(),
            version_opt matches Some(version) ==> version.well_formed() && version
                != VersionId::NONE,
            v.timelines.valid_ticket(write_ticket),
            write_ticket != Ticket::NONE && f.0 < old(self).metas.len() ==> (old(self).frame(
                f,
            ).token is Some ==> (old(self).frame(f).frontier().last_writer matches Some(w) ==> (
            v.ledger.citations(v.node).contains(w) || v.timelines.ticket_covers(write_ticket, w)))),
        ensures
            final(self).consistent(v),
            final(self).preserves_in_flight(old(self), Some(f)),
            final(self).same_directory(old(self)),
            final(self).same_other_pins(old(self), None),
            r.is_ok() == (f.0 < old(self).metas.len() && old(self).meta(f).state == STATE_MUTABLE
                && !old(self).meta(f).queued() && !old(self).meta(f).reserved() && old(self).meta(
                f,
            ).active_local_reads == 0),
            r.is_err() ==> *final(self) == *old(self),
            r.is_ok() ==> {
                &&& final(self).meta(f).state == STATE_SEALING
                &&& !final(self).meta(f).queued()
                &&& !final(self).meta(f).reserved()
                &&& final(self).meta(f).token_checked_out() == old(self).meta(f).token_checked_out()
                &&& final(self).meta(f).active_local_reads == 0
                &&& final(self).meta(f).overflow() == old(self).meta(f).overflow()
                &&& final(self).meta(f).inline_read_tickets == old(self).meta(f).inline_read_tickets
                &&& final(self).frame(f).tier == old(self).frame(f).tier
                &&& final(self).frame(f).slot == old(self).frame(f).slot
                &&& final(self).frame(f).token == old(self).frame(f).token
                &&& final(self).frame(f).bound_key == key_opt
                &&& final(self).frame(f).bound_version == version_opt
                &&& final(self).meta(f).last_write_ticket == if write_ticket != Ticket::NONE {
                    write_ticket
                } else {
                    old(self).meta(f).last_write_ticket
                }
            },
    {
        if f.0 as usize >= self.metas.len() {
            return Err(CoreError::InvalidArgument);
        }
        let idx = f.0 as usize;
        let m = &self.metas[idx];
        let flags = m.flags;
        assert((flags & (2u8 | 4u8)) == 0u8 <==> ((flags & 2u8) == 0u8 && (flags & 4u8) == 0u8))
            by (bit_vector);
        if m.state != STATE_MUTABLE || (flags & (FLAG_IN_READY_QUEUE | FLAG_RESERVED)) != 0
            || m.active_local_reads != 0 {
            return Err(CoreError::WouldConflict);
        }
        assert(self.valid_frame(f, v));
        let ghost before = *self;
        self.metas[idx].state = STATE_SEALING;
        self.metas[idx].version_packed = match version_opt {
            Some(ver) => ver.pack(),
            None => 0,
        };
        if !write_ticket.is_none() {
            self.metas[idx].last_write_ticket = write_ticket;
        }
        if let Some(key) = key_opt {
            self.bindings[idx].0 = key;
        }
        proof {
            let tracked g = self.ghosts.borrow_mut().tracked_borrow_mut(f.0 as nat);
            g.bound_key = key_opt;
            g.bound_version = version_opt;
            assert(self.ghosts_spec()@.dom() =~= before.ghosts_spec()@.dom());
            assert forall|j: int| 0 <= j < 5 implies v.timelines.valid_ticket(
                #[trigger] self.meta(f).ticket(j),
            ) by {
                assert(v.timelines.valid_ticket(before.meta(f).ticket(j)));
            }
            if write_ticket != Ticket::NONE {
                if before.frame(f).token is Some {
                    if let Some(w) = before.frame(f).frontier().last_writer {
                        assert(v.ledger.citations(v.node).contains(w) || v.timelines.ticket_covers(
                            write_ticket,
                            w,
                        ));
                    }
                    assert forall|r| #[trigger]
                        self.frame(f).frontier().readers.contains(r) implies self.meta(f).accounts(
                        self.ovf(f),
                        &v.timelines,
                        v.node,
                        &v.ledger,
                        r,
                    ) by {
                        assert(before.frame(f).frontier().readers.contains(r));
                        assert(before.meta(f).accounts(
                            before.ovf(f),
                            &v.timelines,
                            v.node,
                            &v.ledger,
                            r,
                        ));
                    }
                }
            } else {
                self.preserve_coverage(before, f, v);
            }
            self.queues_unchanged_off_frame(before, f, v);
            self.restore_frame(before, f, v);
        }
        Ok(())
    }

    /// Return a transient parked `STATE_SEALING` frame (`bound_key == None`) back to `STATE_MUTABLE`.
    pub(crate) fn unseal_transient_to_mut(&mut self, f: FrameId, Ghost(v): Ghost<KernelView>) -> (r:
        Result<(), CoreError>)
        requires
            old(self).consistent(v),
        ensures
            final(self).consistent(v),
            final(self).preserves_in_flight(old(self), Some(f)),
            final(self).same_directory(old(self)),
            final(self).same_other_pins(old(self), None),
            r.is_ok() == (f.0 < old(self).metas.len() && old(self).meta(f).state == STATE_SEALING
                && !old(self).meta(f).queued() && !old(self).meta(f).reserved() && !old(self).meta(
                f,
            ).token_checked_out() && old(self).meta(f).active_local_reads == 0 && old(self).frame(
                f,
            ).bound_version is None),
            r.is_err() ==> *final(self) == *old(self),
            r.is_ok() ==> final(self).meta(f).state == STATE_MUTABLE && !final(self).meta(
                f,
            ).token_checked_out() && final(self).frame(f).token == old(self).frame(f).token
                && final(self).frame(f).bound_key is None && final(self).frame(
                f,
            ).bound_version is None,
    {
        if f.0 as usize >= self.metas.len() {
            return Err(CoreError::InvalidArgument);
        }
        assert(self.valid_frame(f, v));
        assert(VersionId::decoded(0) == VersionId::NONE) by (compute);
        let idx = f.0 as usize;
        let m = &self.metas[idx];
        let flags = m.flags;
        assert((flags & (2u8 | 4u8 | 8u8)) == 0u8 <==> ((flags & 2u8) == 0u8 && (flags & 4u8) == 0u8
            && (flags & 8u8) == 0u8)) by (bit_vector);
        assert((m.version_packed == 0) == (self.frame(f).bound_version is None)) by {
            if let Some(ver) = self.frame(f).bound_version {
                if m.version_packed == 0 {
                    crate::spec::lemma_version_pack_unpack(ver, 0);
                    assert(ver == VersionId::decoded(0));
                }
            }
        }
        if m.state != STATE_SEALING || (flags & (FLAG_IN_READY_QUEUE | FLAG_RESERVED
            | FLAG_TOKEN_CHECKED_OUT)) != 0 || m.active_local_reads != 0 || m.version_packed != 0 {
            return Err(CoreError::WouldConflict);
        }
        let ghost before = *self;
        assert(before.frame(f).bound_version is None);
        assert(before.frame(f).bound_key is None);
        self.metas[idx].state = STATE_MUTABLE;
        proof {
            assert(self.meta(f).valid_tickets(&v.timelines)) by {
                assert forall|j: int| 0 <= j < 5 implies v.timelines.valid_ticket(
                    #[trigger] self.meta(f).ticket(j),
                ) by {
                    assert(v.timelines.valid_ticket(before.meta(f).ticket(j)));
                }
            }
            self.preserve_coverage(before, f, v);
            assert(self.frame(f).binding(self.meta(f), &v.timelines));
            assert(self.frame(f).authority(self.meta(f), v.id()));
            self.queues_unchanged_off_frame(before, f, v);
            self.restore_frame(before, f, v);
        }
        Ok(())
    }

    pub(crate) fn begin_sealing(
        &mut self,
        f: FrameId,
        key_opt: Option<ObjectKey>,
        version_opt: Option<VersionId>,
        table: &TimelineTable,
        Ghost(v): Ghost<KernelView>,
    ) -> (r: Result<(), CoreError>)
        requires
            old(self).consistent(v),
            key_opt.is_some() == version_opt.is_some(),
            version_opt matches Some(version) ==> version.well_formed(),
            *table == v.timelines,
        ensures
            final(self).preserves_in_flight(old(self), None),
            final(self).same_directory(old(self)),
            final(self).same_other_pins(old(self), None),
            final(self).frame(f).token == old(self).frame(f).token,
            final(self).meta(f).flags == old(self).meta(f).flags,
            final(self).meta(f).active_local_reads == old(self).meta(f).active_local_reads,
            final(self).meta(f).active_fenced_leases == old(self).meta(f).active_fenced_leases,
            final(self).meta(f).last_write_ticket == old(self).meta(f).last_write_ticket,
            final(self).meta(f).inline_read_tickets == old(self).meta(f).inline_read_tickets,
            f.0 < old(self).metas.len() && old(self).meta(f).state == STATE_EMPTY && !old(
                self,
            ).meta(f).queued() && !old(self).meta(f).reserved() && old(self).meta(f).reusable(
                old(self).ovf(f),
                table,
            ) && (version_opt matches Some(ver) ==> ver != VersionId::NONE) ==> r.is_ok(),
            final(self).consistent(v),
            r.is_err() ==> *final(self) == *old(self),
            r.is_ok() ==> final(self).meta(f).state == STATE_SEALING && final(self).frame(
                f,
            ).bound_key == key_opt && final(self).frame(f).bound_version == version_opt,
    {
        if f.0 as usize >= self.metas.len() {
            return Err(CoreError::InvalidArgument);
        }
        let index = f.0 as usize;
        let flags = self.metas[index].flags;
        assert((flags & (2u8 | 4u8)) == 0u8 <==> ((flags & 2u8) == 0u8 && (flags & 4u8) == 0u8))
            by (bit_vector);
        if self.metas[index].state != STATE_EMPTY || (flags & (FLAG_IN_READY_QUEUE | FLAG_RESERVED))
            != 0 {
            return Err(CoreError::WouldConflict);
        }
        if let Some(version) = version_opt {
            if version.seq == 0 && version.origin_node == 0 {
                return Err(CoreError::InvalidArgument);
            }
        }
        assert(self.valid_frame(f, v));
        if !self.is_reusable_observed(table, f) {
            return Err(CoreError::WouldConflict);
        }
        self.bind_sealing(f, key_opt, version_opt, Ghost(v));
        Ok(())
    }

    /// Commit a backend-neutral ordered handoff using the victim's position in its draining queue.
    pub(crate) fn begin_ordered_sealing(
        &mut self,
        f: FrameId,
        tier: TierId,
        queue_index: usize,
        key: ObjectKey,
        version: VersionId,
        Ghost(after): Ghost<ISet<TransferEvent>>,
        Ghost(covered): Ghost<ISet<TransferEvent>>,
        Ghost(v): Ghost<KernelView>,
    ) -> (r: Result<(), CoreError>)
        requires
            old(self).consistent(v),
            version.well_formed(),
            tier.valid(old(self).num_tiers),
            f.0 < old(self).metas.len(),
            old(self).meta(f).ordered_eligible(),
            old(self).meta(f).ordered(&v.timelines, covered),
            after.subset_of(v.ledger.submitted.dom()),
            covered.subset_of(
                foundation::tracked::closure_from(
                    v.ledger.submitted.map(),
                    after.union(v.ledger.citations(v.node)),
                ),
            ),
        ensures
            final(self).consistent(v),
            final(self).preserves_in_flight(old(self), None),
            final(self).same_directory(old(self)),
            final(self).same_other_pins(old(self), None),
            r.is_err() ==> *final(self) == *old(self),
            r.is_ok() ==> final(self).meta(f).state == STATE_SEALING && final(self).frame(
                f,
            ).bound_key == Some(key) && final(self).frame(f).bound_version == Some(version)
                && final(self).frame(f).writable(v.id(), v.node, &v.ledger, covered)
                && final(self).frame(f).write_admitted_in(v.node, &v.ledger, after),
    {
        let t = tier.as_index();
        if queue_index >= self.draining_queue[t].len() || self.draining_queue[t][queue_index].0
            != f.0 || (version.origin_node == 0 && version.seq == 0) {
            return Err(CoreError::InvalidArgument);
        }
        proof {
            assert(self.tier_queues(t as int, &v.timelines));
            self.lemma_ordered_handoff_admits_writer(
                f,
                &v.timelines,
                v.node,
                &v.ledger,
                after,
                covered,
            );
        }
        self.remove_draining(t, queue_index, Ghost(v));
        self.bind_sealing(f, Some(key), Some(version), Ghost(v));
        Ok(())
    }

    /// Transition a parked sealing frame to published after its write is completed,
    /// preserving any attached sealing reads and read watermarks.
    pub(crate) fn publish_frame(
        &mut self,
        f: FrameId,
        writer: Ticket,
        Ghost(cert): Ghost<ValueCertificate>,
        Ghost(v): Ghost<KernelView>,
    )
        requires
            old(self).except_frame(f, v),
            old(self).frame(f).bound_key is Some,
            old(self).frame(f).bound_version is Some,
            old(self).versions_spec()@.contains_key(old(self).frame(f).bound_version->Some_0)
                ==> old(self).versions_spec()@[old(self).frame(f).bound_version->Some_0]
                == cert.bytes,
            old(self).meta(f).state == STATE_SEALING,
            !old(self).meta(f).queued(),
            !old(self).meta(f).reserved(),
            !old(self).meta(f).token_checked_out(),
            old(self).frame(f).binding(old(self).meta(f), &v.timelines),
            old(self).frame(f).authority(old(self).meta(f), v.id()),
            old(self).frame(f).covered(
                old(self).meta(f),
                old(self).ovf(f),
                &v.timelines,
                v.node,
                &v.ledger,
            ),
            old(self).frame(f).completed_writes(cert),
            cert.slot == old(self).frame(f).slot,
            cert.bytes.len() == cert.slot.slot_len,
            v.timelines.issued(writer.timeline_id(), writer.sequence()),
            writer != Ticket::NONE,
            cert.writer == v.timelines.events_spec()@[(writer.timeline_id(), writer.sequence())],
            old(self).frame(f).tier.valid(old(self).num_tiers),
            cert.slot.loc.node == v.node,
            cert.slot.slot_len == old(self).tier_frame_size(old(self).frame(f).tier),
            cert.slot.is_full(),
        ensures
            final(self).num_tiers == old(self).num_tiers,
            final(self).frame_size == old(self).frame_size,
            final(self).tier_frame_sizes == old(self).tier_frame_sizes,
            final(self).versions_spec()@ == old(self).versions_spec()@.insert(
                old(self).frame(f).bound_version.unwrap(),
                cert.bytes,
            ),
            final(self).frame(f) == (FrameGhost { cert: Some(cert), ..old(self).frame(f) }),
            final(self).consistent(v),
            final(self).preserves_in_flight(old(self), Some(f)),
            final(self).same_other_pins(old(self), None),
            final(self).bindings == old(self).bindings,
            final(self).metas.len() == old(self).metas.len(),
            final(self).frame(f).bound_version == old(self).frame(f).bound_version,
            final(self).frame(f).bound_key == old(self).frame(f).bound_key,
            final(self).frame(f).tier == old(self).frame(f).tier,
            forall|g: FrameId|
                g != f && g.0 < old(self).metas.len() ==> #[trigger] final(self).meta(g) == old(
                    self,
                ).meta(g) && final(self).ovf(g) == old(self).ovf(g) && final(self).frame(g) == old(
                    self,
                ).frame(g),
            old(self).versions_spec()@.submap_of(final(self).versions_spec()@),
            final(self).versions_spec()@[final(self).frame(f).bound_version->Some_0] == cert.bytes,
            final(self).meta(f).state == STATE_PUBLISHED,
            final(self).meta(f).active_local_reads == old(self).meta(f).active_local_reads,
            final(self).meta(f).active_fenced_leases == old(self).meta(f).active_fenced_leases,
            final(self).meta(f).inline_read_tickets == old(self).meta(f).inline_read_tickets,
            final(self).ovf(f) == old(self).ovf(f),
            final(self).frame(f).cert == Some(cert),
            final(self).meta(f).last_write_ticket == writer,
    {
        proof {
            self.versions = Ghost(
                self.versions_spec()@.insert(self.frame(f).bound_version->Some_0, cert.bytes),
            );
        }
        let m = &mut self.metas[f.0 as usize];
        let old_flags = m.flags;
        m.state = STATE_PUBLISHED;
        m.last_write_ticket = writer;
        m.flags = old_flags & FLAG_READ_OVERFLOW;
        assert((old_flags & 1u8) & 1u8 == (old_flags & 1u8) && (old_flags & 1u8) & 2u8 == 0u8 && (
        old_flags & 1u8) & 4u8 == 0u8 && (old_flags & 1u8) & 8u8 == 0u8) by (bit_vector);
        proof {
            assert(old(self).valid_frame(f, v));
            assert(old(self).frame(f).token is Some);
            self.ghosts.borrow_mut().tracked_borrow_mut(f.0 as nat).cert = Some(cert);
            assert(self.ghosts_spec()@.dom() =~= old(self).ghosts_spec()@.dom());
            assert(self.frame(f).token == old(self).frame(f).token);
            assert(self.frame(f).slot == old(self).frame(f).slot);
            assert(self.frame(f).live_shares() =~= old(self).frame(f).live_shares());
            assert(!self.meta(f).token_checked_out());
            assert(!self.meta(f).queued());
            assert(!self.meta(f).reserved());
            assert(self.meta(f).state == STATE_PUBLISHED);
            assert(self.meta(f).active_local_reads == old(self).meta(f).active_local_reads);
            assert(self.meta(f).active_fenced_leases == old(self).meta(f).active_fenced_leases);
            assert(self.frame(f).local_shares == old(self).frame(f).local_shares);
            assert(self.frame(f).fenced_shares == old(self).frame(f).fenced_shares);
            if let Some(tok) = self.frame(f).token {
                assert(tok.well_formed() && tok.instance_id() == v.id() && tok.key() == self.frame(
                    f,
                ).slot.loc);
            }
            assert(v.timelines.valid_ticket(writer));
            assert forall|i: int| 0 <= i < 5 implies v.timelines.valid_ticket(
                #[trigger] self.meta(f).ticket(i),
            ) by {
                if i < 4 {
                    assert(v.timelines.valid_ticket(old(self).meta(f).ticket(i)));
                } else {
                    assert(self.meta(f).ticket(4) == writer);
                }
            }
            assert(self.meta(f).valid_tickets(&v.timelines));
            assert(self.frame(f).binding(self.meta(f), &v.timelines));
            assert(self.frame(f).authority(self.meta(f), v.id()));
            assert forall|r| #[trigger]
                self.frame(f).frontier().readers.contains(r) implies self.meta(f).accounts(
                self.ovf(f),
                &v.timelines,
                v.node,
                &v.ledger,
                r,
            ) by {
                assert(old(self).frame(f).frontier().readers.contains(r));
                assert(old(self).meta(f).accounts(
                    old(self).ovf(f),
                    &v.timelines,
                    v.node,
                    &v.ledger,
                    r,
                ));
            }
            assert(self.frame(f).covered(
                self.meta(f),
                self.ovf(f),
                &v.timelines,
                v.node,
                &v.ledger,
            ));
            assert(self.valid_frame(f, v));
            self.queues_unchanged_off_frame(*old(self), f, v);
            self.restore_frame(*old(self), f, v);
        }
    }

    /// Re-install a checked-out `SlotToken` and publish the sealing frame in one step.
    pub(crate) fn publish_with_token(
        &mut self,
        f: FrameId,
        Tracked(tok): Tracked<SlotToken>,
        writer: Ticket,
        Ghost(cert): Ghost<ValueCertificate>,
        Ghost(v): Ghost<KernelView>,
    )
        requires
            old(self).consistent(v),
            f.0 < old(self).metas.len(),
            old(self).meta(f).state == STATE_SEALING,
            !old(self).meta(f).queued(),
            !old(self).meta(f).reserved(),
            old(self).frame(f).token is None,
            old(self).frame(f).bound_key is Some,
            old(self).frame(f).bound_version is Some,
            old(self).versions_spec()@.contains_key(old(self).frame(f).bound_version->Some_0)
                ==> old(self).versions_spec()@[old(self).frame(f).bound_version->Some_0]
                == cert.bytes,
            slot_is_owned(tok, v.id(), old(self).frame(f).slot.loc),
            slot_frontier(tok).readers.subset_of(v.ledger.citations(v.node)),
            slot_frontier(tok).last_writer == Some(cert.writer),
            cert.slot == old(self).frame(f).slot,
            cert.bytes.len() == cert.slot.slot_len,
            v.timelines.issued(writer.timeline_id(), writer.sequence()),
            writer != Ticket::NONE,
            cert.writer == v.timelines.events_spec()@[(writer.timeline_id(), writer.sequence())],
        ensures
            final(self).num_tiers == old(self).num_tiers,
            final(self).frame_size == old(self).frame_size,
            final(self).tier_frame_sizes == old(self).tier_frame_sizes,
            final(self).versions_spec()@ == old(self).versions_spec()@.insert(
                old(self).frame(f).bound_version.unwrap(),
                cert.bytes,
            ),
            final(self).frame(f) == (FrameGhost {
                token: Some(tok),
                cert: Some(cert),
                ..old(self).frame(f)
            }),
            final(self).consistent(v),
            final(self).preserves_in_flight(old(self), Some(f)),
            final(self).same_other_pins(old(self), None),
            final(self).bindings == old(self).bindings,
            final(self).metas.len() == old(self).metas.len(),
            final(self).frame(f).bound_version == old(self).frame(f).bound_version,
            final(self).frame(f).bound_key == old(self).frame(f).bound_key,
            final(self).frame(f).tier == old(self).frame(f).tier,
            forall|g: FrameId|
                g != f && g.0 < old(self).metas.len() ==> #[trigger] final(self).meta(g) == old(
                    self,
                ).meta(g) && final(self).ovf(g) == old(self).ovf(g) && final(self).frame(g) == old(
                    self,
                ).frame(g),
            old(self).versions_spec()@.submap_of(final(self).versions_spec()@),
            final(self).versions_spec()@[final(self).frame(f).bound_version->Some_0] == cert.bytes,
            final(self).meta(f).state == STATE_PUBLISHED,
            final(self).frame(f).cert == Some(cert),
            final(self).meta(f).last_write_ticket == writer,
    {
        proof {
            assert(old(self).valid_frame(f, v));
            let tracked mut g = self.ghosts.borrow_mut().tracked_remove(f.0 as nat);
            g.token = Some(tok);
            self.ghosts.borrow_mut().tracked_insert(f.0 as nat, g);
            assert(self.ghosts_spec()@.dom() =~= old(self).ghosts_spec()@.dom());
            assert(self.frame(f).slot == old(self).frame(f).slot);
            assert(self.frame(f).tier == old(self).frame(f).tier);
            assert(self.frame(f).cert == old(self).frame(f).cert);
            assert(self.values_agree());
            assert(self.separated());
        }
        let flags = self.metas[f.0 as usize].flags;
        self.metas[f.0 as usize].flags = flags & !FLAG_TOKEN_CHECKED_OUT;
        self.metas[f.0 as usize].last_write_ticket = writer;
        assert((flags & !8u8) & 1u8 == (flags & 1u8) && (flags & !8u8) & 2u8 == (flags & 2u8) && (
        flags & !8u8) & 4u8 == (flags & 4u8) && (flags & !8u8) & 8u8 == 0u8) by (bit_vector);
        proof {
            assert(v.timelines.valid_ticket(writer));
            assert forall|i: int| 0 <= i < 5 implies v.timelines.valid_ticket(
                #[trigger] self.meta(f).ticket(i),
            ) by {
                if i < 4 {
                    assert(v.timelines.valid_ticket(old(self).meta(f).ticket(i)));
                } else {
                    assert(self.meta(f).ticket(4) == writer);
                }
            }
            self.queues_unchanged_off_frame(*old(self), f, v);
            self.prove_valid_frames_unchanged(
                *old(self),
                Some(f.0 as nat),
                v.id(),
                v.node,
                &v.timelines,
                &v.ledger,
            );
            assert forall|r| #[trigger]
                self.frame(f).frontier().readers.contains(r) implies self.meta(f).accounts(
                self.ovf(f),
                &v.timelines,
                v.node,
                &v.ledger,
                r,
            ) by {
                assert(v.ledger.citations(v.node).contains(r));
            }
            assert(self.except_frame(f, v));
        }
        let ghost mid = *self;
        self.publish_frame(f, writer, Ghost(cert), Ghost(v));
        proof {
            assert forall|g: FrameId|
                g != f && g.0 < old(self).metas.len() implies #[trigger] self.meta(g) == old(
                self,
            ).meta(g) && self.ovf(g) == old(self).ovf(g) && self.frame(g) == old(self).frame(g) by {
                assert(mid.meta(g) == old(self).meta(g));
                assert(mid.ovf(g) == old(self).ovf(g));
                assert(mid.frame(g) == old(self).frame(g));
            }
        }
    }

    pub fn evict_frame(&mut self, f: FrameId, tier: TierId, Ghost(v): Ghost<KernelView>) -> (r:
        Result<(), CoreError>)
        requires
            old(self).consistent(v),
            f.0 < old(self).metas_spec().len(),
            old(self).frame(f).tier == tier,
        ensures
            final(self).num_tiers_spec() == old(self).num_tiers_spec(),
            final(self).versions_spec() == old(self).versions_spec(),
            final(self).frame_size_spec() == old(self).frame_size_spec(),
            final(self).tier_frame_sizes_spec() == old(self).tier_frame_sizes_spec(),
            final(self).overflow_seqs_spec() == old(self).overflow_seqs_spec(),
            final(self).metas_spec().len() == old(self).metas_spec().len(),
            final(self).consistent(v),
            final(self).bindings_spec() == old(self).bindings_spec(),
            r.is_ok() == (old(self).meta(f).state == STATE_PUBLISHED),
            forall|g: FrameId|
                g != f && g.0 < old(self).metas_spec().len() ==> #[trigger] final(self).meta(g)
                    == old(self).meta(g),
            r.is_ok() ==> final(self).meta(f).state == STATE_DRAINING,
            final(self).meta(f).active_fenced_leases == old(self).meta(f).active_fenced_leases,
            final(self).ghosts_spec() == old(self).ghosts_spec(),
            r.is_err() ==> *final(self) == *old(self),
    {
        let i = f.0 as usize;
        if self.metas[i].state != STATE_PUBLISHED {
            return Err(CoreError::StaleReplica);
        }
        assert(self.valid_frame(f, v));
        let t = tier.as_index();
        self.draining_queue[t].push(f);
        self.metas[i].state = STATE_DRAINING;
        self.metas[i].flags &= !FLAG_IN_READY_QUEUE;
        let ghost flags = old(self).meta(f).flags;
        assert((flags & !2u8) & 2u8 == 0u8 && ((flags & !2u8) & 1u8) == (flags & 1u8) && ((flags
            & !2u8) & 4u8) == (flags & 4u8) && ((flags & !2u8) & 8u8) == (flags & 8u8))
            by (bit_vector);
        assert forall|u: int| 0 <= u < self.num_tiers implies #[trigger] self.tier_queues(
            u,
            &v.timelines,
        ) by {
            assert(old(self).tier_queues(u, &v.timelines));
        }
        proof {
            self.preserve_coverage(*old(self), f, v);
            self.restore_frame(*old(self), f, v);
        }
        Ok(())
    }

    /// Move a parked `STATE_MUTABLE` or `STATE_SEALING` frame to `STATE_DRAINING` (`token is Some`).
    pub(crate) fn move_to_draining(&mut self, f: FrameId, tier: TierId, Ghost(v): Ghost<KernelView>)
        requires
            old(self).consistent(v),
            f.0 < old(self).metas.len(),
            old(self).frame(f).tier == tier,
            old(self).meta(f).state == STATE_MUTABLE || old(self).meta(f).state == STATE_SEALING,
            !old(self).meta(f).queued(),
            !old(self).meta(f).reserved(),
            !old(self).meta(f).token_checked_out(),
        ensures
            final(self).num_tiers == old(self).num_tiers,
            final(self).versions == old(self).versions,
            final(self).frame_size == old(self).frame_size,
            final(self).tier_frame_sizes == old(self).tier_frame_sizes,
            final(self).overflow_seqs == old(self).overflow_seqs,
            final(self).metas.len() == old(self).metas.len(),
            final(self).consistent(v),
            final(self).preserves_in_flight(old(self), Some(f)),
            final(self).same_directory(old(self)),
            final(self).same_other_pins(old(self), None),
            final(self).bindings == old(self).bindings,
            final(self).ghosts == old(self).ghosts,
            final(self).meta(f).state == STATE_DRAINING,
            !final(self).meta(f).queued(),
            !final(self).meta(f).reserved(),
            !final(self).meta(f).token_checked_out(),
            final(self).meta(f).active_local_reads == old(self).meta(f).active_local_reads,
            final(self).meta(f).active_fenced_leases == old(self).meta(f).active_fenced_leases,
            forall|g: FrameId|
                g != f && g.0 < old(self).metas.len() ==> #[trigger] final(self).meta(g) == old(
                    self,
                ).meta(g),
    {
        assert(self.valid_frame(f, v));
        let i = f.0 as usize;
        let t = tier.as_index();
        self.draining_queue[t].push(f);
        self.metas[i].state = STATE_DRAINING;
        let ghost flags = old(self).meta(f).flags;
        self.metas[i].flags &= !FLAG_IN_READY_QUEUE;
        assert((flags & !2u8) & 2u8 == 0u8 && ((flags & !2u8) & 1u8) == (flags & 1u8) && ((flags
            & !2u8) & 4u8) == (flags & 4u8) && ((flags & !2u8) & 8u8) == (flags & 8u8))
            by (bit_vector);
        assert forall|u: int| 0 <= u < self.num_tiers implies #[trigger] self.tier_queues(
            u,
            &v.timelines,
        ) by {
            assert(old(self).tier_queues(u, &v.timelines));
        }
        proof {
            self.preserve_coverage(*old(self), f, v);
            self.restore_frame(*old(self), f, v);
        }
    }

    pub(crate) fn tickets_retired(&self, table: &TimelineTable, f: FrameId) -> (r: bool)
        requires
            f.0 < self.metas.len(),
            self.overflow_seqs.len() == self.metas.len(),
            table.bounds(),
            self.ovf(f).len() <= table.count,
            self.meta(f).valid_tickets(table),
        ensures
            r == (table.retired(self.meta(f).last_write_ticket) && (if self.meta(f).overflow() {
                FrameSyncMeta::overflow_retired(self.ovf(f), table)
            } else {
                forall|i: int|
                    0 <= i < 4 ==> table.retired(#[trigger] self.meta(f).inline_read_tickets[i])
            })),
    {
        let m = &self.metas[f.0 as usize];
        assert(m.ticket(4) == m.last_write_ticket);
        if !table.is_retired(m.last_write_ticket) {
            return false;
        }
        if m.flags & FLAG_READ_OVERFLOW != 0 {
            return self.frame_overflow_retired(table, f);
        }
        for i in 0..4
            invariant
                forall|j: int| 0 <= j < i ==> table.retired(#[trigger] m.inline_read_tickets[j]),
        {
            assert(m.ticket(i as int) == m.inline_read_tickets[i as int]);
            if !table.is_retired(m.inline_read_tickets[i]) {
                return false;
            }
        }
        true
    }

    /// Release a parked `STATE_MUTABLE` frame: returns to `STATE_EMPTY` immediately if all
    /// readers and watermarks are retired, otherwise transitions to `STATE_DRAINING` (`token is Some`).
    pub(crate) fn free_mut(
        &mut self,
        f: FrameId,
        tier: TierId,
        table: &TimelineTable,
        fence_ticket: Ticket,
        Ghost(v): Ghost<KernelView>,
    ) -> (r: Result<bool, CoreError>)
        requires
            old(self).consistent(v),
            *table == v.timelines,
            f.0 < old(self).metas.len(),
            old(self).frame(f).tier == tier,
            table.valid_ticket(fence_ticket),
        ensures
            final(self).preserves_in_flight(old(self), Some(f)),
            final(self).same_directory(old(self)),
            final(self).same_other_pins(old(self), None),
            final(self).consistent(v),
            r.is_ok() == (old(self).meta(f).state == STATE_MUTABLE && !old(self).meta(f).queued()
                && !old(self).meta(f).reserved() && !old(self).meta(f).token_checked_out()),
            r.is_err() ==> *final(self) == *old(self),
            r == Ok(true) ==> final(self).meta(f).state == STATE_EMPTY && final(self).meta(
                f,
            ).queued(),
            r == Ok(false) ==> final(self).meta(f).state == STATE_DRAINING && !final(self).meta(
                f,
            ).queued() && final(self).frame(f).token is Some,
    {
        let m = &self.metas[f.0 as usize];
        let flags = m.flags;
        assert((flags & (2u8 | 4u8 | 8u8)) == 0u8 <==> ((flags & 2u8) == 0u8 && (flags & 4u8) == 0u8
            && (flags & 8u8) == 0u8)) by (bit_vector);
        if m.state != STATE_MUTABLE || (flags & (FLAG_IN_READY_QUEUE | FLAG_RESERVED
            | FLAG_TOKEN_CHECKED_OUT)) != 0 {
            return Err(CoreError::WouldConflict);
        }
        assert(self.valid_frame(f, v));
        if !fence_ticket.is_none() {
            self.record_read_ticket(table, f, fence_ticket, Ghost(v));
        } else {
            assert(Ticket::NONE.sequence() == 0) by (compute);
        }
        assert(self.valid_frame(f, v));
        let m = &self.metas[f.0 as usize];
        if m.active_local_reads == 0 && m.active_fenced_leases == 0 && self.tickets_retired(
            table,
            f,
        ) {
            let t = tier.as_index();
            proof {
                assert(m.ticket(4) == m.last_write_ticket);
                assert forall|j: int| 0 <= j < 5 && (!m.overflow() || j == 4) implies table.retired(
                    #[trigger] m.ticket(j),
                ) by {
                    if j < 4 {
                        assert(m.ticket(j) == m.inline_read_tickets[j]);
                    }
                }
                self.frame(f).prove_frontier_ordered(
                    *m,
                    self.ovf(f),
                    table,
                    v.node,
                    &v.ledger,
                    ISet::empty(),
                );
                assert(self.tier_queues(t as int, table));
            }
            self.return_to_ready(f, t, Ghost(v));
            Ok(true)
        } else {
            self.move_to_draining(f, tier, Ghost(v));
            Ok(false)
        }
    }

    /// Release a parked `STATE_SEALING` frame (`token is Some`), attaching `fence_ticket`
    /// and returning to `STATE_EMPTY` if already reusable or `STATE_DRAINING` otherwise.
    pub(crate) fn free_in_flight_parked(
        &mut self,
        f: FrameId,
        tier: TierId,
        table: &TimelineTable,
        fence_ticket: Ticket,
        Ghost(v): Ghost<KernelView>,
    ) -> (r: Result<bool, CoreError>)
        requires
            old(self).consistent(v),
            *table == v.timelines,
            f.0 < old(self).metas.len(),
            old(self).frame(f).tier == tier,
            table.valid_ticket(fence_ticket),
        ensures
            final(self).preserves_in_flight(old(self), Some(f)),
            final(self).same_directory(old(self)),
            final(self).same_other_pins(old(self), None),
            final(self).consistent(v),
            r.is_ok() == (old(self).meta(f).state == STATE_SEALING && !old(self).meta(f).queued()
                && !old(self).meta(f).reserved() && !old(self).meta(f).token_checked_out()),
            r.is_err() ==> *final(self) == *old(self),
            r == Ok(true) ==> final(self).meta(f).state == STATE_EMPTY && final(self).meta(
                f,
            ).queued(),
            r == Ok(false) ==> final(self).meta(f).state == STATE_DRAINING && !final(self).meta(
                f,
            ).queued() && final(self).frame(f).token is Some,
    {
        let m = &self.metas[f.0 as usize];
        let flags = m.flags;
        assert((flags & (2u8 | 4u8 | 8u8)) == 0u8 <==> ((flags & 2u8) == 0u8 && (flags & 4u8) == 0u8
            && (flags & 8u8) == 0u8)) by (bit_vector);
        if m.state != STATE_SEALING || (flags & (FLAG_IN_READY_QUEUE | FLAG_RESERVED
            | FLAG_TOKEN_CHECKED_OUT)) != 0 {
            return Err(CoreError::WouldConflict);
        }
        assert(self.valid_frame(f, v));
        if !fence_ticket.is_none() {
            self.record_read_ticket(table, f, fence_ticket, Ghost(v));
        } else {
            assert(Ticket::NONE.sequence() == 0) by (compute);
        }
        assert(self.valid_frame(f, v));
        let m = &self.metas[f.0 as usize];
        if m.active_local_reads == 0 && m.active_fenced_leases == 0 && self.tickets_retired(
            table,
            f,
        ) {
            let t = tier.as_index();
            proof {
                assert(m.ticket(4) == m.last_write_ticket);
                assert forall|j: int| 0 <= j < 5 && (!m.overflow() || j == 4) implies table.retired(
                    #[trigger] m.ticket(j),
                ) by {
                    if j < 4 {
                        assert(m.ticket(j) == m.inline_read_tickets[j]);
                    }
                }
                self.frame(f).prove_frontier_ordered(
                    *m,
                    self.ovf(f),
                    table,
                    v.node,
                    &v.ledger,
                    ISet::empty(),
                );
                assert(self.tier_queues(t as int, table));
            }
            self.return_to_ready(f, t, Ghost(v));
            Ok(true)
        } else {
            self.move_to_draining(f, tier, Ghost(v));
            Ok(false)
        }
    }

    pub(crate) fn abort_sealing(
        &mut self,
        f: FrameId,
        tier: TierId,
        table: &TimelineTable,
        Ghost(v): Ghost<KernelView>,
    ) -> (r: Result<(), CoreError>)
        requires
            old(self).consistent(v),
            *table == v.timelines,
            f.0 < old(self).metas.len(),
            old(self).frame(f).tier == tier,
            old(self).frame(f).token is Some,
        ensures
            final(self).preserves_in_flight(old(self), Some(f)),
            final(self).same_directory(old(self)),
            final(self).same_other_pins(old(self), None),
            final(self).consistent(v),
            r.is_ok() ==> final(self).meta(f).state == STATE_EMPTY && final(self).meta(f).queued(),
            r.is_err() ==> *final(self) == *old(self),
    {
        let m = &self.metas[f.0 as usize];
        let flags = m.flags;
        assert((flags & (4u8 | 8u8)) == 0u8 <==> ((flags & 4u8) == 0u8 && (flags & 8u8) == 0u8))
            by (bit_vector);
        if m.state != STATE_SEALING || m.active_local_reads != 0 || m.active_fenced_leases != 0 || (
        flags & (FLAG_RESERVED | FLAG_TOKEN_CHECKED_OUT)) != 0 {
            return Err(CoreError::WouldConflict);
        }
        assert(self.valid_frame(f, v));
        if !self.tickets_retired(table, f) {
            return Err(CoreError::WouldConflict);
        }
        let t = tier.as_index();
        proof {
            assert(m.ticket(4) == m.last_write_ticket);
            assert forall|j: int| 0 <= j < 5 && (!m.overflow() || j == 4) implies table.retired(
                #[trigger] m.ticket(j),
            ) by {
                if j < 4 {
                    assert(m.ticket(j) == m.inline_read_tickets[j]);
                }
            }
            self.frame(f).prove_frontier_ordered(
                *m,
                self.ovf(f),
                table,
                v.node,
                &v.ledger,
                ISet::empty(),
            );
            assert(self.tier_queues(t as int, table));
        }
        self.return_to_ready(f, t, Ghost(v));
        Ok(())
    }

    pub fn reclaim_draining(
        &mut self,
        table: &TimelineTable,
        tier: TierId,
        budget: usize,
        Ghost(v): Ghost<KernelView>,
    ) -> (reclaimed: usize)
        requires
            old(self).consistent(v),
            tier.valid(old(self).num_tiers_spec()),
            v.timelines == *table,
        ensures
            final(self).preserves_in_flight(old(self), None),
            final(self).same_directory(old(self)),
            final(self).same_other_pins(old(self), None),
            final(self).consistent(v),
            reclaimed <= budget,
            final(self).ready_queue_spec()[tier.index() as int].len() == old(
                self,
            ).ready_queue_spec()[tier.index() as int].len() + reclaimed,
            final(self).draining_queue_spec()[tier.index() as int].len() + reclaimed == old(
                self,
            ).draining_queue_spec()[tier.index() as int].len(),
    {
        let t = tier.as_index();
        let limit = budget.min(self.draining_queue[t].len());
        let mut reclaimed = 0;
        for _visited in 0..limit
            invariant
                self.consistent(v),
                self.same_directory(old(self)),
                self.preserves_in_flight(old(self), None),
                self.same_other_pins(old(self), None),
                reclaimed <= _visited,
                self.ready_queue[t as int].len() == old(self).ready_queue[t as int].len()
                    + reclaimed,
                self.draining_queue[t as int].len() + reclaimed == old(
                    self,
                ).draining_queue[t as int].len(),
        {
            let n = self.draining_queue[t].len();
            let i = if self.draining_cursor[t] >= n {
                0
            } else {
                self.draining_cursor[t]
            };
            let f = self.draining_queue[t][i];
            assert(self.tier_queues(t as int, table));
            assert(self.valid_frame(f, v));
            if self.is_reusable_observed(table, f) {
                proof {
                    self.lemma_observed_reusable_admits_any_write(f, table, v.node, &v.ledger);
                }
                self.remove_draining(t, i, Ghost(v));
                self.return_to_ready(f, t, Ghost(v));
                reclaimed += 1;
                self.set_cursor(t, i, Ghost(v));
            } else {
                self.set_cursor(t, i + 1, Ghost(v));
            }
        }
        reclaimed
    }
}

} // verus!
