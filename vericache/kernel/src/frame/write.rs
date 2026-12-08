use super::*;

verus! {

impl FrameTable {
    pub open spec fn replaced_token(&self, before: Self, f: FrameId) -> bool {
        &&& self.num_tiers_spec() == before.num_tiers_spec() && self.bindings_spec()
            == before.bindings_spec() && self.metas_spec() == before.metas_spec()
            && self.overflow_seqs_spec() == before.overflow_seqs_spec() && self.versions_spec()
            == before.versions_spec() && self.frame_size_spec() == before.frame_size_spec()
            && self.tier_frame_sizes_spec() == before.tier_frame_sizes_spec()
        &&& self.ready_queue_spec() == before.ready_queue_spec() && self.draining_queue_spec()
            == before.draining_queue_spec() && self.draining_cursor_spec()
            == before.draining_cursor_spec()
        &&& self.ghosts_spec()@.dom() == before.ghosts_spec()@.dom()
        &&& self.frame(f) == (FrameGhost { token: self.frame(f).token, ..before.frame(f) })
        &&& forall|i: nat|
            i < self.metas_spec().len() && i != f.0 ==> (#[trigger] self.ghosts_spec()@[i])
                == before.ghosts_spec()@[i]
    }

    /// Check out the exclusive `SlotToken` from a `STATE_MUTABLE` or `STATE_SEALING` frame
    /// while preserving `FrameTable::consistent(v)`. Sets `FLAG_TOKEN_CHECKED_OUT`.
    pub(crate) fn checkout_in_flight_token(
        &mut self,
        f: FrameId,
        Ghost(v): Ghost<KernelView>,
    ) -> (tok: Tracked<SlotToken>)
        requires
            old(self).consistent(v),
            f.0 < old(self).metas.len(),
            old(self).meta(f).state == STATE_MUTABLE || old(self).meta(f).state == STATE_SEALING,
            !old(self).meta(f).queued(),
            !old(self).meta(f).reserved(),
            !old(self).meta(f).token_checked_out(),
            old(self).meta(f).active_local_reads == 0,
            old(self).frame(f).token is Some,
        ensures
            final(self).consistent(v),
            final(self).same_directory(old(self)),
            final(self).preserves_in_flight(old(self), Some(f)),
            final(self).same_other_pins(old(self), None),
            final(self).preserves_fenced_leases(old(self)),
            final(self).metas.len() == old(self).metas.len(),
            final(self).meta(f) == (FrameSyncMeta {
                flags: old(self).meta(f).flags | FLAG_TOKEN_CHECKED_OUT,
                ..old(self).meta(f)
            }),
            final(self).meta(f).token_checked_out(),
            !final(self).meta(f).queued(),
            !final(self).meta(f).reserved(),
            final(self).meta(f).overflow() == old(self).meta(f).overflow(),
            final(self).frame(f) == (FrameGhost { token: None, ..old(self).frame(f) }),
            final(self).ovf(f) == old(self).ovf(f),
            forall|other: FrameId|
                other.0 < old(self).metas.len() && other != f ==> #[trigger] final(self).meta(other)
                    == old(self).meta(other) && final(self).ovf(other) == old(self).ovf(other)
                    && final(self).frame(other) == old(self).frame(other),
            Some(tok@) == old(self).frame(f).token,
    {
        let ghost before = *self;
        proof {
            assert(before.valid_frame(f, v));
        }
        let ghost old_flags = self.metas[f.0 as int].flags;
        let flags_val = self.metas[f.0 as usize].flags;
        self.metas[f.0 as usize].flags = flags_val | FLAG_TOKEN_CHECKED_OUT;
        assert((old_flags | 8u8) & 1u8 == (old_flags & 1u8) && (old_flags | 8u8) & 2u8 == (old_flags
            & 2u8) && (old_flags | 8u8) & 4u8 == (old_flags & 4u8) && (old_flags | 8u8) & 8u8
            != 0u8) by (bit_vector);
        let tracked tok;
        proof {
            let tracked mut g = self.ghosts.borrow_mut().tracked_remove(f.0 as nat);
            tok = g.token.tracked_take();
            self.ghosts.borrow_mut().tracked_insert(f.0 as nat, g);
            assert(self.ghosts_spec()@.dom() =~= before.ghosts_spec()@.dom());
            assert forall|i: int| 0 <= i < 5 implies v.timelines.valid_ticket(
                #[trigger] self.meta(f).ticket(i),
            ) by {
                assert(v.timelines.valid_ticket(before.meta(f).ticket(i)));
            }
            assert(self.valid_frame(f, v));
            self.queues_unchanged_off_frame(before, f, v);
            self.restore_frame(before, f, v);
        }
        Tracked(tok)
    }

    /// Return a checked-out `SlotToken` into a `STATE_MUTABLE` or `STATE_SEALING` frame
    /// after an observed or aborted write. Moves the frame to `ready_queue` if immediately
    /// reusable (all tickets and `fence_ticket` retired), or to `draining_queue` otherwise.
    pub(crate) fn abort_checked_out_write(
        &mut self,
        f: FrameId,
        tier: TierId,
        table: &TimelineTable,
        fence_ticket: Ticket,
        Tracked(tok): Tracked<SlotToken>,
        Ghost(v): Ghost<KernelView>,
    ) -> (reclaimed: bool)
        requires
            old(self).consistent(v),
            *table == v.timelines,
            f.0 < old(self).metas.len(),
            old(self).meta(f).state == STATE_MUTABLE || old(self).meta(f).state == STATE_SEALING,
            old(self).frame(f).tier == tier,
            !old(self).meta(f).queued(),
            !old(self).meta(f).reserved(),
            old(self).meta(f).token_checked_out(),
            old(self).frame(f).token is None,
            table.valid_ticket(fence_ticket),
            slot_is_owned(tok, v.id(), old(self).frame(f).slot.loc),
            write_admitted(slot_frontier(tok), v.ledger.citations(v.node)),
        ensures
            final(self).consistent(v),
            final(self).same_directory(old(self)),
            final(self).same_other_pins(old(self), None),
            final(self).preserves_in_flight(old(self), Some(f)),
            final(self).frame(f).token == Some(tok),
            !final(self).meta(f).reserved(),
            !final(self).meta(f).token_checked_out(),
            reclaimed ==> final(self).meta(f).state == STATE_EMPTY && final(self).meta(f).queued(),
            !reclaimed ==> final(self).meta(f).state == STATE_DRAINING && !final(self).meta(
                f,
            ).queued(),
            (fence_ticket == Ticket::NONE && !old(self).meta(f).overflow() && forall|j: int|
                0 <= j < 4 ==> table.retired(#[trigger] old(self).meta(f).inline_read_tickets[j]))
                ==> reclaimed,
    {
        let ghost before = *self;
        proof {
            assert(before.valid_frame(f, v));
            let tracked mut g = self.ghosts.borrow_mut().tracked_remove(f.0 as nat);
            g.token = Some(tok);
            self.ghosts.borrow_mut().tracked_insert(f.0 as nat, g);
            assert(self.ghosts_spec()@.dom() =~= before.ghosts_spec()@.dom());
        }
        let ghost old_flags = self.metas[f.0 as int].flags;
        let flags_val = self.metas[f.0 as usize].flags;
        self.metas[f.0 as usize].flags = flags_val & !FLAG_TOKEN_CHECKED_OUT;
        self.metas[f.0 as usize].last_write_ticket = fence_ticket;
        assert((old_flags & !8u8) & 1u8 == (old_flags & 1u8) && (old_flags & !8u8) & 2u8 == (
        old_flags & 2u8) && (old_flags & !8u8) & 4u8 == (old_flags & 4u8) && (old_flags & !8u8)
            & 8u8 == 0u8) by (bit_vector);
        proof {
            assert forall|i: int| 0 <= i < 5 implies table.valid_ticket(
                #[trigger] self.meta(f).ticket(i),
            ) by {
                if i < 4 {
                    assert(table.valid_ticket(before.meta(f).ticket(i)));
                } else {
                    assert(self.meta(f).ticket(4) == fence_ticket);
                }
            }
            assert forall|r| #[trigger]
                self.frame(f).frontier().readers.contains(r) implies self.meta(f).accounts(
                self.ovf(f),
                table,
                v.node,
                &v.ledger,
                r,
            ) by {
                assert(v.ledger.citations(v.node).contains(r));
            }
            assert(self.valid_frame(f, v));
            self.queues_unchanged_off_frame(before, f, v);
            self.restore_frame(before, f, v);
        }
        if self.tickets_retired(table, f) {
            let t = tier.as_index();
            proof {
                let m = self.meta(f);
                assert(m.ticket(4) == m.last_write_ticket);
                assert forall|j: int| 0 <= j < 5 && (!m.overflow() || j == 4) implies table.retired(
                    #[trigger] m.ticket(j),
                ) by {
                    if j < 4 {
                        assert(m.ticket(j) == m.inline_read_tickets[j]);
                    }
                }
                self.frame(f).prove_frontier_ordered(
                    m,
                    self.ovf(f),
                    table,
                    v.node,
                    &v.ledger,
                    ISet::empty(),
                );
                assert(self.tier_queues(t as int, table));
            }
            self.return_to_ready(f, t, Ghost(v));
            true
        } else {
            self.move_to_draining(f, tier, Ghost(v));
            false
        }
    }

    /// A reaped completion, including a short or failed I/O, retires a parked
    /// in-flight frame's exact write even when an earlier request holds the
    /// timeline prefix back.
    pub(crate) fn discard_observed_write(
        &mut self,
        f: FrameId,
        tier: TierId,
        Ghost(v): Ghost<KernelView>,
    )
        requires
            old(self).consistent(v),
            f.0 < old(self).metas.len(),
            old(self).meta(f).state == STATE_MUTABLE || old(self).meta(f).state == STATE_SEALING,
            old(self).frame(f).tier == tier,
            !old(self).meta(f).queued(),
            !old(self).meta(f).reserved(),
            !old(self).meta(f).token_checked_out(),
            old(self).frame(f).writable(v.id(), v.node, &v.ledger, ISet::empty()),
        ensures
            final(self).consistent(v),
            final(self).same_directory(old(self)),
            final(self).same_other_pins(old(self), None),
            final(self).preserves_in_flight(old(self), Some(f)),
            final(self).meta(f).state == STATE_EMPTY && final(self).meta(f).queued(),
    {
        assert(self.valid_frame(f, v));
        let t = tier.as_index();
        assert(self.tier_queues(t as int, &v.timelines));
        self.metas[f.0 as usize].last_write_ticket = Ticket::NONE;
        proof {
            assert forall|i: int| 0 <= i < 5 implies v.timelines.valid_ticket(
                #[trigger] self.meta(f).ticket(i),
            ) by {
                assert(v.timelines.valid_ticket(old(self).meta(f).ticket(i)));
            }
            assert(self.frame(f).frontier().readers.subset_of(v.ledger.citations(v.node))) by {
                assert(old(self).frame(f).frontier().readers.subset_of(
                    v.ledger.citations(v.node).union(ISet::empty()),
                ));
            }
            assert(self.valid_frame(f, v));
            self.queues_unchanged_off_frame(*old(self), f, v);
            self.restore_frame(*old(self), f, v);
        }
        self.return_to_ready(f, t, Ghost(v));
    }

    /// Park a checked-out `STATE_MUTABLE` or `STATE_SEALING` frame back into `FrameTable`
    /// with its write ticket so asynchronous completion or subsequent reads can proceed.
    pub(crate) fn park_in_flight_write(
        &mut self,
        f: FrameId,
        writer: Ticket,
        Tracked(tok): Tracked<SlotToken>,
        Ghost(v): Ghost<KernelView>,
    )
        requires
            old(self).consistent(v),
            f.0 < old(self).metas.len(),
            (old(self).meta(f).state == STATE_MUTABLE || old(self).meta(f).state == STATE_SEALING)
                && !old(self).meta(f).queued() && !old(self).meta(f).reserved() && old(self).meta(
                f,
            ).token_checked_out(),
            old(self).frame(f).token is None,
            v.timelines.valid_ticket(writer),
            slot_is_owned(tok, v.id(), old(self).frame(f).slot.loc),
            forall|r| #[trigger]
                slot_frontier(tok).readers.contains(r) ==> old(self).meta(f).accounts(
                    old(self).ovf(f),
                    &v.timelines,
                    v.node,
                    &v.ledger,
                    r,
                ),
            slot_frontier(tok).last_writer matches Some(w) ==> v.ledger.citations(v.node).contains(
                w,
            ) || v.timelines.ticket_covers(writer, w),
        ensures
            final(self).consistent(v),
            final(self).preserves_in_flight(old(self), Some(f)),
            final(self).same_directory(old(self)),
            final(self).same_other_pins(old(self), None),
            final(self).preserves_fenced_leases(old(self)),
            final(self).meta(f).state == old(self).meta(f).state,
            !final(self).meta(f).queued(),
            !final(self).meta(f).reserved(),
            !final(self).meta(f).token_checked_out(),
            final(self).meta(f).last_write_ticket == writer,
            final(self).meta(f).inline_read_tickets == old(self).meta(f).inline_read_tickets,
            final(self).meta(f).overflow() == old(self).meta(f).overflow(),
            final(self).frame(f) == (FrameGhost { token: Some(tok), ..old(self).frame(f) }),
            final(self).bindings == old(self).bindings,
            final(self).ovf(f) == old(self).ovf(f),
            forall|other: FrameId|
                other.0 < old(self).metas.len() && other != f ==> #[trigger] final(self).meta(other)
                    == old(self).meta(other) && final(self).ovf(other) == old(self).ovf(other)
                    && final(self).frame(other) == old(self).frame(other),
    {
        let ghost before = *self;
        let ghost old_flags = self.meta(f).flags;
        let m = &mut self.metas[f.0 as usize];
        m.last_write_ticket = writer;
        m.flags &= FLAG_READ_OVERFLOW;
        assert((old_flags & 1u8) & 1u8 == (old_flags & 1u8) && (old_flags & 1u8) & 2u8 == 0u8 && (
        old_flags & 1u8) & 4u8 == 0u8 && (old_flags & 1u8) & 8u8 == 0u8) by (bit_vector);
        proof {
            assert(before.valid_frame(f, v));
            let tracked mut g = self.ghosts.borrow_mut().tracked_remove(f.0 as nat);
            g.token = Some(tok);
            self.ghosts.borrow_mut().tracked_insert(f.0 as nat, g);
            assert(self.ghosts_spec()@.dom() =~= before.ghosts_spec()@.dom());
            assert forall|i: int| 0 <= i < 5 implies v.timelines.valid_ticket(
                #[trigger] self.meta(f).ticket(i),
            ) by {
                if i < 4 {
                    assert(v.timelines.valid_ticket(before.meta(f).ticket(i)));
                }
            }
            assert(self.valid_frame(f, v));
            self.queues_unchanged_off_frame(before, f, v);
            self.restore_frame(before, f, v);
        }
    }
}

} // verus!
