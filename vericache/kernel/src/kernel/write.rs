#![cfg_attr(verus_only, verifier::loop_isolation(false))]
use super::*;

verus! {

broadcast use {
    vstd::map::group_map_lemmas,
    vstd::imap::group_imap_lemmas,
    vstd::iset::group_iset_lemmas,
};

impl CacheCore {
    pub fn allocate_version(&mut self) -> (r: Result<VersionId, CoreError>)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).node_id_spec() == old(self).node_id_spec(),
            final(self).runtime_id() == old(self).runtime_id(),
            final(self).tiers_spec() == old(self).tiers_spec(),
            final(self).timelines_spec() == old(self).timelines_spec(),
            final(self).frames_spec() == old(self).frames_spec(),
            final(self).catalog_spec() == old(self).catalog_spec(),
            final(self).ledger_spec() == old(self).ledger_spec(),
            final(self).version_seq_start_spec() == old(self).version_seq_start_spec(),
            final(self).version_seq_limit_spec() == old(self).version_seq_limit_spec(),
            final(self).active_leases_spec() == old(self).active_leases_spec(),
            final(self).free_lease_slots_spec() == old(self).free_lease_slots_spec(),
            final(self).lease_generation_spec() == old(self).lease_generation_spec(),
            final(self).spec_spec() == old(self).spec_spec(),
            final(self).version_registry_spec() == old(self).version_registry_spec(),
            match r {
                Err(e) => e == CoreError::SequenceExhausted && old(self).next_version_seq_spec()
                    == old(self).version_seq_limit_spec() && *final(self) == *old(self),
                Ok(v) => v == (VersionId {
                    origin_node: old(self).node_id_spec(),
                    seq: old(self).next_version_seq_spec(),
                }) && v.well_formed() && v != VersionId::NONE && !old(
                    self,
                ).frames_spec().versions_spec()@.contains_key(v)
                    && final(self).next_version_seq_spec() == old(self).next_version_seq_spec() + 1,
            },
    {
        if self.next_version_seq >= self.version_seq_limit {
            return Err(CoreError::SequenceExhausted);
        }
        let seq = self.next_version_seq;
        self.next_version_seq = seq + 1;
        Ok(VersionId { origin_node: self.node_id, seq })
    }

    /// Reserve a ready frame on `tier` with a freshly allocated version and check
    /// out its exclusive `SlotToken` while keeping `CacheCore::well_formed()` true.
    pub fn begin_write(&mut self, tier: TierId, key: ObjectKey) -> (r: Result<
        (WriteHandle, Tracked<SlotToken>),
        CoreError,
    >)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).node_id_spec() == old(self).node_id_spec(),
            final(self).runtime_id() == old(self).runtime_id(),
            final(self).tiers_spec() == old(self).tiers_spec(),
            final(self).timelines_spec() == old(self).timelines_spec(),
            final(self).catalog_spec() == old(self).catalog_spec(),
            final(self).ledger_spec() == old(self).ledger_spec(),
            final(self).version_seq_start_spec() == old(self).version_seq_start_spec(),
            final(self).version_seq_limit_spec() == old(self).version_seq_limit_spec(),
            final(self).active_leases_spec() == old(self).active_leases_spec(),
            final(self).free_lease_slots_spec() == old(self).free_lease_slots_spec(),
            final(self).lease_generation_spec() == old(self).lease_generation_spec(),
            final(self).spec_spec() == old(self).spec_spec(),
            final(self).version_registry_spec() == old(self).version_registry_spec(),
            final(self).frames_spec().same_directory(&old(self).frames_spec()),
            final(self).frames_spec().preserves_in_flight(&old(self).frames_spec(), None),
            final(self).frames_spec().same_other_pins(&old(self).frames_spec(), None),
            final(self).frames_spec().preserves_fenced_leases(&old(self).frames_spec()),
            match r {
                Err(_) => *final(self) == *old(self),
                Ok((handle, tok)) => {
                    let f = handle.frame;
                    let g = final(self).frames_spec().frame(f);
                    let m = final(self).frames_spec().meta(f);
                    &&& tier.valid(old(self).tiers_spec().len())
                    &&& handle.tier == tier
                    &&& handle.key == key
                    &&& handle.slot@ == g.slot
                    &&& handle.version == (VersionId {
                        origin_node: old(self).node_id_spec(),
                        seq: old(self).next_version_seq_spec(),
                    })
                    &&& handle.version.well_formed() && handle.version != VersionId::NONE
                    &&& !old(self).frames_spec().versions_spec()@.contains_key(handle.version)
                    &&& final(self).next_version_seq_spec() == old(self).next_version_seq_spec() + 1
                    &&& old(self).frames_spec().meta(f).state == STATE_EMPTY
                    &&& !old(self).frames_spec().meta(f).reserved()
                    &&& f.0 < final(self).frames_spec().metas_spec().len()
                    &&& m.state == STATE_SEALING && !m.queued() && !m.reserved()
                        && m.token_checked_out() && !m.overflow()
                    &&& forall|j: int|
                        0 <= j < 4 ==> final(self).timelines_spec().retired(
                            #[trigger] m.inline_read_tickets[j],
                        )
                    &&& forall|j: int|
                        0 <= j < 4 ==> #[trigger] m.inline_read_tickets[j] == Ticket::NONE
                    &&& g.tier == tier && g.bound_key == Some(key)
                    &&& g.bound_version == Some(handle.version)
                    &&& g.token is None
                    &&& slot_is_owned(tok@, final(self).instance_id(), g.slot.loc)
                    &&& write_admitted(slot_frontier(tok@), final(self).citations())
                },
            },
    {
        if tier.as_index() >= self.tiers.len() {
            return Err(CoreError::UnsupportedTier);
        }
        if self.frames.ready_queue[tier.as_index()].is_empty() {
            return Err(CoreError::CapacityExhausted);
        }
        if self.next_version_seq >= self.version_seq_limit {
            return Err(CoreError::SequenceExhausted);
        }
        let seq = self.next_version_seq;
        let version = VersionId { origin_node: self.node_id, seq };
        let ghost v = self.kernel_view();
        let (f, tok) = self.frames.reserve_ready_with_token(
            tier,
            key,
            version,
            &self.timelines,
            Ghost(v),
        )?;
        let ghost slot = self.frames.frame(f).slot;
        self.next_version_seq = seq + 1;
        proof {
            assert forall|j: int| 0 <= j < 4 implies self.timelines.retired(
                #[trigger] self.frames.meta(f).inline_read_tickets[j],
            ) by {
                assert(self.frames.meta(f).ticket(j) == self.frames.meta(f).inline_read_tickets[j]);
            }
            Self::lemma_same_directory_preserves_state(
                &self.catalog,
                &old(self).frames,
                &self.frames,
                v,
                v,
            );
        }
        Ok((WriteHandle { frame: f, tier, key, version, slot: Ghost(slot) }, tok))
    }

    /// Reserve a ready frame on `tier` for an existing `version` and check out its
    /// exclusive `SlotToken` while keeping `CacheCore::well_formed()` true.
    pub fn begin_write_version(&mut self, tier: TierId, key: ObjectKey, version: VersionId) -> (r:
        Result<(WriteHandle, Tracked<SlotToken>), CoreError>)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).node_id_spec() == old(self).node_id_spec(),
            final(self).runtime_id() == old(self).runtime_id(),
            final(self).tiers_spec() == old(self).tiers_spec(),
            final(self).timelines_spec() == old(self).timelines_spec(),
            final(self).catalog_spec() == old(self).catalog_spec(),
            final(self).ledger_spec() == old(self).ledger_spec(),
            final(self).version_seq_start_spec() == old(self).version_seq_start_spec(),
            final(self).next_version_seq_spec() == old(self).next_version_seq_spec(),
            final(self).version_seq_limit_spec() == old(self).version_seq_limit_spec(),
            final(self).active_leases_spec() == old(self).active_leases_spec(),
            final(self).free_lease_slots_spec() == old(self).free_lease_slots_spec(),
            final(self).lease_generation_spec() == old(self).lease_generation_spec(),
            final(self).spec_spec() == old(self).spec_spec(),
            final(self).version_registry_spec() == old(self).version_registry_spec(),
            final(self).frames_spec().same_directory(&old(self).frames_spec()),
            final(self).frames_spec().preserves_in_flight(&old(self).frames_spec(), None),
            final(self).frames_spec().same_other_pins(&old(self).frames_spec(), None),
            final(self).frames_spec().preserves_fenced_leases(&old(self).frames_spec()),
            match r {
                Err(_) => *final(self) == *old(self),
                Ok((handle, tok)) => {
                    let f = handle.frame;
                    let g = final(self).frames_spec().frame(f);
                    let m = final(self).frames_spec().meta(f);
                    &&& tier.valid(old(self).tiers_spec().len())
                    &&& handle.tier == tier
                    &&& handle.key == key
                    &&& handle.slot@ == g.slot
                    &&& handle.version == version
                    &&& version.well_formed() && version != VersionId::NONE
                    &&& (version.origin_node != old(self).node_id_spec() || version.seq < old(
                        self,
                    ).next_version_seq_spec() || version.seq >= old(self).version_seq_limit_spec())
                    &&& old(self).frames_spec().meta(f).state == STATE_EMPTY
                    &&& !old(self).frames_spec().meta(f).reserved()
                    &&& f.0 < final(self).frames_spec().metas_spec().len()
                    &&& m.state == STATE_SEALING && !m.queued() && !m.reserved()
                        && m.token_checked_out() && !m.overflow()
                    &&& forall|j: int|
                        0 <= j < 4 ==> final(self).timelines_spec().retired(
                            #[trigger] m.inline_read_tickets[j],
                        )
                    &&& forall|j: int|
                        0 <= j < 4 ==> #[trigger] m.inline_read_tickets[j] == Ticket::NONE
                    &&& g.tier == tier && g.bound_key == Some(key)
                    &&& g.bound_version == Some(version)
                    &&& g.token is None
                    &&& slot_is_owned(tok@, final(self).instance_id(), g.slot.loc)
                    &&& write_admitted(slot_frontier(tok@), final(self).citations())
                },
            },
    {
        if tier.as_index() >= self.tiers.len() {
            return Err(CoreError::UnsupportedTier);
        }
        if !version.well_formed() || (version.origin_node == 0 && version.seq == 0) {
            return Err(CoreError::InvalidArgument);
        }
        if version.origin_node == self.node_id && version.seq >= self.next_version_seq
            && version.seq < self.version_seq_limit {
            return Err(CoreError::InvalidArgument);
        }
        let ghost v = self.kernel_view();
        let (f, tok) = self.frames.reserve_ready_with_token(
            tier,
            key,
            version,
            &self.timelines,
            Ghost(v),
        )?;
        let ghost slot = self.frames.frame(f).slot;
        proof {
            assert forall|j: int| 0 <= j < 4 implies self.timelines.retired(
                #[trigger] self.frames.meta(f).inline_read_tickets[j],
            ) by {
                assert(self.frames.meta(f).ticket(j) == self.frames.meta(f).inline_read_tickets[j]);
            }
            Self::lemma_same_directory_preserves_state(
                &self.catalog,
                &old(self).frames,
                &self.frames,
                v,
                v,
            );
        }
        Ok((WriteHandle { frame: f, tier, key, version, slot: Ghost(slot) }, tok))
    }

    /// Allocate a parked `STATE_MUTABLE` anonymous frame on `tier` (`token is Some`).
    pub fn begin_mut(&mut self, tier: TierId) -> (r: Result<FrameId, CoreError>)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).node_id_spec() == old(self).node_id_spec(),
            final(self).runtime_id() == old(self).runtime_id(),
            final(self).tiers_spec() == old(self).tiers_spec(),
            final(self).timelines_spec() == old(self).timelines_spec(),
            final(self).catalog_spec() == old(self).catalog_spec(),
            final(self).ledger_spec() == old(self).ledger_spec(),
            final(self).version_seq_start_spec() == old(self).version_seq_start_spec(),
            final(self).next_version_seq_spec() == old(self).next_version_seq_spec(),
            final(self).version_seq_limit_spec() == old(self).version_seq_limit_spec(),
            final(self).active_leases_spec() == old(self).active_leases_spec(),
            final(self).free_lease_slots_spec() == old(self).free_lease_slots_spec(),
            final(self).lease_generation_spec() == old(self).lease_generation_spec(),
            final(self).spec_spec() == old(self).spec_spec(),
            final(self).version_registry_spec() == old(self).version_registry_spec(),
            final(self).frames_spec().same_directory(&old(self).frames_spec()),
            final(self).frames_spec().preserves_in_flight(&old(self).frames_spec(), None),
            final(self).frames_spec().same_other_pins(&old(self).frames_spec(), None),
            final(self).frames_spec().preserves_fenced_leases(&old(self).frames_spec()),
            match r {
                Err(_) => *final(self) == *old(self),
                Ok(f) => {
                    let g = final(self).frames_spec().frame(f);
                    let m = final(self).frames_spec().meta(f);
                    &&& tier.valid(old(self).tiers_spec().len())
                    &&& old(self).frames_spec().meta(f).state == STATE_EMPTY
                    &&& !old(self).frames_spec().meta(f).reserved()
                    &&& f.0 < final(self).frames_spec().metas_spec().len()
                    &&& m.state == STATE_MUTABLE && g.tier == tier
                    &&& !m.queued() && !m.reserved() && !m.token_checked_out()
                    &&& m.active_local_reads == 0 && m.active_fenced_leases == 0
                    &&& g.bound_key is None && g.bound_version is None
                    &&& g.token is Some
                    &&& g.writable(
                        final(self).instance_id(),
                        final(self).node(),
                        &final(self).ledger_spec()@,
                        ISet::empty(),
                    )
                },
            },
    {
        if tier.as_index() >= self.tiers.len() {
            return Err(CoreError::UnsupportedTier);
        }
        let ghost v = self.kernel_view();
        let f = self.frames.alloc_mut_frame(tier, &self.timelines, Ghost(v))?;
        proof {
            Self::lemma_same_directory_preserves_state(
                &self.catalog,
                &old(self).frames,
                &self.frames,
                v,
                v,
            );
        }
        Ok(f)
    }

    /// Check out the exclusive `SlotToken` from an idle parked `STATE_MUTABLE` or
    /// `STATE_SEALING` frame (`active_local_reads == 0 && !token_checked_out()`).
    pub fn checkout_in_flight_token(&mut self, f: FrameId) -> (r: Result<
        Tracked<SlotToken>,
        CoreError,
    >)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).node_id_spec() == old(self).node_id_spec(),
            final(self).runtime_id() == old(self).runtime_id(),
            final(self).tiers_spec() == old(self).tiers_spec(),
            final(self).timelines_spec() == old(self).timelines_spec(),
            final(self).catalog_spec() == old(self).catalog_spec(),
            final(self).ledger_spec() == old(self).ledger_spec(),
            final(self).version_seq_start_spec() == old(self).version_seq_start_spec(),
            final(self).next_version_seq_spec() == old(self).next_version_seq_spec(),
            final(self).version_seq_limit_spec() == old(self).version_seq_limit_spec(),
            final(self).active_leases_spec() == old(self).active_leases_spec(),
            final(self).free_lease_slots_spec() == old(self).free_lease_slots_spec(),
            final(self).lease_generation_spec() == old(self).lease_generation_spec(),
            final(self).spec_spec() == old(self).spec_spec(),
            final(self).version_registry_spec() == old(self).version_registry_spec(),
            final(self).frames_spec().same_directory(&old(self).frames_spec()),
            final(self).frames_spec().preserves_in_flight(&old(self).frames_spec(), Some(f)),
            final(self).frames_spec().same_other_pins(&old(self).frames_spec(), None),
            final(self).frames_spec().preserves_fenced_leases(&old(self).frames_spec()),
            r.is_ok() == (f.0 < old(self).frames_spec().metas_spec().len()
                && FrameTable::is_in_flight_state(old(self).frames_spec().meta(f).state) && !old(
                self,
            ).frames_spec().meta(f).queued() && !old(self).frames_spec().meta(f).reserved() && !old(
                self,
            ).frames_spec().meta(f).token_checked_out() && old(self).frames_spec().meta(
                f,
            ).active_local_reads == 0),
            r.is_err() ==> *final(self) == *old(self),
            r matches Ok(tok) ==> {
                &&& final(self).frames_spec().meta(f).state == old(self).frames_spec().meta(f).state
                &&& !final(self).frames_spec().meta(f).queued()
                &&& !final(self).frames_spec().meta(f).reserved()
                &&& final(self).frames_spec().meta(f).token_checked_out()
                &&& final(self).frames_spec().meta(f).active_local_reads == 0
                &&& final(self).frames_spec().meta(f).overflow() == old(self).frames_spec().meta(
                    f,
                ).overflow()
                &&& final(self).frames_spec().meta(f).inline_read_tickets == old(
                    self,
                ).frames_spec().meta(f).inline_read_tickets
                &&& final(self).frames_spec().meta(f).last_write_ticket == old(
                    self,
                ).frames_spec().meta(f).last_write_ticket
                &&& final(self).frames_spec().ovf(f) == old(self).frames_spec().ovf(f)
                &&& final(self).frames_spec().frame(f).tier == old(self).frames_spec().frame(f).tier
                &&& final(self).frames_spec().frame(f).slot == old(self).frames_spec().frame(f).slot
                &&& final(self).frames_spec().frame(f).bound_key == old(self).frames_spec().frame(
                    f,
                ).bound_key
                &&& final(self).frames_spec().frame(f).bound_version == old(
                    self,
                ).frames_spec().frame(f).bound_version
                &&& final(self).frames_spec().frame(f).token is None
                &&& Some(tok@) == old(self).frames_spec().frame(f).token
            },
    {
        hide(CacheCore::service);
        hide(ServiceSpec::well_formed);
        hide(ServiceSpec::valid_versions);
        hide(ServiceSpec::directory_valid);
        hide(ServiceSpec::valid_arena_frame_sizes);
        hide(replica_valid);
        if f.0 as usize >= self.frames.metas.len() {
            return Err(CoreError::InvalidArgument);
        }
        let m = &self.frames.metas[f.0 as usize];
        proof {
            let fl = m.flags;
            assert((fl & (FLAG_IN_READY_QUEUE | FLAG_RESERVED | FLAG_TOKEN_CHECKED_OUT)) == 0u8
                <==> ((fl & FLAG_IN_READY_QUEUE) == 0u8 && (fl & FLAG_RESERVED) == 0u8 && (fl
                & FLAG_TOKEN_CHECKED_OUT) == 0u8)) by (bit_vector);
        }
        if (m.state != STATE_MUTABLE && m.state != STATE_SEALING) || (m.flags & (FLAG_IN_READY_QUEUE
            | FLAG_RESERVED | FLAG_TOKEN_CHECKED_OUT)) != 0 || m.active_local_reads != 0 {
            return Err(CoreError::WouldConflict);
        }
        let ghost v = self.kernel_view();
        proof {
            assert(self.frames.valid_frame(f, v));
        }
        let tok = self.frames.checkout_in_flight_token(f, Ghost(v));
        proof {
            Self::lemma_same_directory_preserves_state(
                &self.catalog,
                &old(self).frames,
                &self.frames,
                v,
                v,
            );
        }
        Ok(tok)
    }

    /// Park a checked-out `STATE_MUTABLE` or `STATE_SEALING` frame back into `FrameTable`.
    pub fn park_in_flight_write(
        &mut self,
        f: FrameId,
        Tracked(tok): Tracked<SlotToken>,
        writer_ticket: Ticket,
    )
        requires
            old(self).well_formed(),
            f.0 < old(self).frames_spec().metas_spec().len(),
            FrameTable::is_in_flight_state(old(self).frames_spec().meta(f).state),
            !old(self).frames_spec().meta(f).queued(),
            !old(self).frames_spec().meta(f).reserved(),
            old(self).frames_spec().meta(f).token_checked_out(),
            old(self).frames_spec().frame(f).token is None,
            old(self).timelines_spec().valid_ticket(writer_ticket),
            slot_is_owned(tok, old(self).instance_id(), old(self).frames_spec().frame(f).slot.loc),
            forall|r| #[trigger]
                slot_frontier(tok).readers.contains(r) ==> old(self).frames_spec().meta(f).accounts(
                    old(self).frames_spec().ovf(f),
                    &old(self).timelines_spec(),
                    old(self).node(),
                    &old(self).ledger_spec()@,
                    r,
                ),
            slot_frontier(tok).last_writer matches Some(w) ==> old(self).citations().contains(w)
                || old(self).timelines_spec().ticket_covers(writer_ticket, w),
        ensures
            final(self).well_formed(),
            final(self).frames_spec().preserves_in_flight(&old(self).frames_spec(), Some(f)),
            final(self).frames_spec().same_directory(&old(self).frames_spec()),
            final(self).frames_spec().same_other_pins(&old(self).frames_spec(), None),
            final(self).frames_spec().preserves_fenced_leases(&old(self).frames_spec()),
            final(self).frames_spec().meta(f).state == old(self).frames_spec().meta(f).state,
            !final(self).frames_spec().meta(f).queued(),
            !final(self).frames_spec().meta(f).reserved(),
            !final(self).frames_spec().meta(f).token_checked_out(),
            final(self).frames_spec().meta(f).last_write_ticket == writer_ticket,
            final(self).frames_spec().frame(f).tier == old(self).frames_spec().frame(f).tier,
            final(self).frames_spec().frame(f).slot == old(self).frames_spec().frame(f).slot,
            final(self).frames_spec().frame(f).bound_key == old(self).frames_spec().frame(
                f,
            ).bound_key,
            final(self).frames_spec().frame(f).bound_version == old(self).frames_spec().frame(
                f,
            ).bound_version,
            final(self).frames_spec().frame(f).token == Some(tok),
            final(self).node_id_spec() == old(self).node_id_spec(),
            final(self).runtime_id() == old(self).runtime_id(),
            final(self).tiers_spec() == old(self).tiers_spec(),
            final(self).timelines_spec() == old(self).timelines_spec(),
            final(self).catalog_spec() == old(self).catalog_spec(),
            final(self).ledger_spec() == old(self).ledger_spec(),
            final(self).version_seq_start_spec() == old(self).version_seq_start_spec(),
            final(self).next_version_seq_spec() == old(self).next_version_seq_spec(),
            final(self).version_seq_limit_spec() == old(self).version_seq_limit_spec(),
            final(self).active_leases_spec() == old(self).active_leases_spec(),
            final(self).free_lease_slots_spec() == old(self).free_lease_slots_spec(),
            final(self).lease_generation_spec() == old(self).lease_generation_spec(),
            final(self).spec_spec() == old(self).spec_spec(),
            final(self).version_registry_spec() == old(self).version_registry_spec(),
    {
        let ghost v = self.kernel_view();
        self.frames.park_in_flight_write(f, writer_ticket, Tracked(tok), Ghost(v));
        proof {
            Self::lemma_same_directory_preserves_state(
                &self.catalog,
                &old(self).frames,
                &self.frames,
                v,
                v,
            );
        }
    }

    /// Freeze an idle `STATE_MUTABLE` frame (`active_local_reads == 0`, parked or checked-out)
    /// into `STATE_SEALING` with a freshly allocated local version and bound `key`.
    pub fn freeze_to_sealing(&mut self, f: FrameId, key: ObjectKey, write_ticket: Ticket) -> (r:
        Result<VersionId, CoreError>)
        requires
            old(self).well_formed(),
            old(self).timelines_spec().valid_ticket(write_ticket),
            write_ticket != Ticket::NONE && f.0 < old(self).frames_spec().metas_spec().len() ==> (
            old(self).frames_spec().frame(f).token is Some ==> (old(self).frames_spec().frame(
                f,
            ).frontier().last_writer matches Some(w) ==> (old(self).citations().contains(w) || old(
                self,
            ).timelines_spec().ticket_covers(write_ticket, w)))),
        ensures
            final(self).well_formed(),
            final(self).node_id_spec() == old(self).node_id_spec(),
            final(self).runtime_id() == old(self).runtime_id(),
            final(self).tiers_spec() == old(self).tiers_spec(),
            final(self).timelines_spec() == old(self).timelines_spec(),
            final(self).catalog_spec() == old(self).catalog_spec(),
            final(self).ledger_spec() == old(self).ledger_spec(),
            final(self).version_seq_start_spec() == old(self).version_seq_start_spec(),
            final(self).version_seq_limit_spec() == old(self).version_seq_limit_spec(),
            final(self).active_leases_spec() == old(self).active_leases_spec(),
            final(self).free_lease_slots_spec() == old(self).free_lease_slots_spec(),
            final(self).lease_generation_spec() == old(self).lease_generation_spec(),
            final(self).spec_spec() == old(self).spec_spec(),
            final(self).version_registry_spec() == old(self).version_registry_spec(),
            final(self).frames_spec().same_directory(&old(self).frames_spec()),
            final(self).frames_spec().preserves_in_flight(&old(self).frames_spec(), Some(f)),
            final(self).frames_spec().same_other_pins(&old(self).frames_spec(), None),
            final(self).frames_spec().preserves_fenced_leases(&old(self).frames_spec()),
            r.is_ok() == (old(self).next_version_seq_spec() < old(self).version_seq_limit_spec()
                && f.0 < old(self).frames_spec().metas_spec().len() && old(self).frames_spec().meta(
                f,
            ).state == STATE_MUTABLE && !old(self).frames_spec().meta(f).queued() && !old(
                self,
            ).frames_spec().meta(f).reserved() && old(self).frames_spec().meta(f).active_local_reads
                == 0),
            r.is_err() ==> *final(self) == *old(self),
            r matches Ok(ver) ==> {
                &&& f.0 < old(self).frames_spec().metas_spec().len()
                &&& old(self).frames_spec().meta(f).state == STATE_MUTABLE
                &&& ver == (VersionId {
                    origin_node: old(self).node_id_spec(),
                    seq: old(self).next_version_seq_spec(),
                })
                &&& ver.well_formed() && ver != VersionId::NONE
                &&& final(self).next_version_seq_spec() == old(self).next_version_seq_spec() + 1
                &&& final(self).frames_spec().meta(f).state == STATE_SEALING
                &&& !final(self).frames_spec().meta(f).queued()
                &&& !final(self).frames_spec().meta(f).reserved()
                &&& final(self).frames_spec().meta(f).token_checked_out() == old(
                    self,
                ).frames_spec().meta(f).token_checked_out()
                &&& final(self).frames_spec().meta(f).active_local_reads == 0
                &&& final(self).frames_spec().meta(f).overflow() == old(self).frames_spec().meta(
                    f,
                ).overflow()
                &&& final(self).frames_spec().meta(f).inline_read_tickets == old(
                    self,
                ).frames_spec().meta(f).inline_read_tickets
                &&& final(self).frames_spec().frame(f).tier == old(self).frames_spec().frame(f).tier
                &&& final(self).frames_spec().frame(f).slot == old(self).frames_spec().frame(f).slot
                &&& final(self).frames_spec().frame(f).token == old(self).frames_spec().frame(
                    f,
                ).token
                &&& final(self).frames_spec().frame(f).bound_key == Some(key)
                &&& final(self).frames_spec().frame(f).bound_version == Some(ver)
            },
    {
        if self.next_version_seq >= self.version_seq_limit {
            return Err(CoreError::SequenceExhausted);
        }
        let seq = self.next_version_seq;
        let version = VersionId { origin_node: self.node_id, seq };
        let ghost v = self.kernel_view();
        self.frames.freeze_to_sealing(f, Some(key), Some(version), write_ticket, Ghost(v))?;
        self.next_version_seq = seq + 1;
        proof {
            Self::lemma_same_directory_preserves_state(
                &self.catalog,
                &old(self).frames,
                &self.frames,
                v,
                v,
            );
        }
        Ok(version)
    }

    /// Freeze an idle `STATE_MUTABLE` frame into `STATE_SEALING` with an explicit `version`.
    pub fn freeze_to_sealing_version(
        &mut self,
        f: FrameId,
        key: ObjectKey,
        version: VersionId,
        write_ticket: Ticket,
    ) -> (r: Result<(), CoreError>)
        requires
            old(self).well_formed(),
            old(self).timelines_spec().valid_ticket(write_ticket),
            write_ticket != Ticket::NONE && f.0 < old(self).frames_spec().metas_spec().len() ==> (
            old(self).frames_spec().frame(f).token is Some ==> (old(self).frames_spec().frame(
                f,
            ).frontier().last_writer matches Some(w) ==> (old(self).citations().contains(w) || old(
                self,
            ).timelines_spec().ticket_covers(write_ticket, w)))),
        ensures
            final(self).well_formed(),
            final(self).node_id_spec() == old(self).node_id_spec(),
            final(self).runtime_id() == old(self).runtime_id(),
            final(self).tiers_spec() == old(self).tiers_spec(),
            final(self).timelines_spec() == old(self).timelines_spec(),
            final(self).catalog_spec() == old(self).catalog_spec(),
            final(self).ledger_spec() == old(self).ledger_spec(),
            final(self).version_seq_start_spec() == old(self).version_seq_start_spec(),
            final(self).next_version_seq_spec() == old(self).next_version_seq_spec(),
            final(self).version_seq_limit_spec() == old(self).version_seq_limit_spec(),
            final(self).active_leases_spec() == old(self).active_leases_spec(),
            final(self).free_lease_slots_spec() == old(self).free_lease_slots_spec(),
            final(self).lease_generation_spec() == old(self).lease_generation_spec(),
            final(self).spec_spec() == old(self).spec_spec(),
            final(self).version_registry_spec() == old(self).version_registry_spec(),
            final(self).frames_spec().same_directory(&old(self).frames_spec()),
            final(self).frames_spec().preserves_in_flight(&old(self).frames_spec(), Some(f)),
            final(self).frames_spec().same_other_pins(&old(self).frames_spec(), None),
            final(self).frames_spec().preserves_fenced_leases(&old(self).frames_spec()),
            r.is_err() ==> *final(self) == *old(self),
            r.is_ok() ==> {
                &&& f.0 < old(self).frames_spec().metas_spec().len()
                &&& old(self).frames_spec().meta(f).state == STATE_MUTABLE
                &&& version.well_formed() && version != VersionId::NONE
                &&& final(self).frames_spec().meta(f).state == STATE_SEALING
                &&& final(self).frames_spec().meta(f).token_checked_out() == old(
                    self,
                ).frames_spec().meta(f).token_checked_out()
                &&& final(self).frames_spec().frame(f).token == old(self).frames_spec().frame(
                    f,
                ).token
                &&& final(self).frames_spec().frame(f).bound_key == Some(key)
                &&& final(self).frames_spec().frame(f).bound_version == Some(version)
            },
    {
        if !version.well_formed() || (version.origin_node == 0 && version.seq == 0) {
            return Err(CoreError::InvalidArgument);
        }
        if version.origin_node == self.node_id && version.seq >= self.next_version_seq
            && version.seq < self.version_seq_limit {
            return Err(CoreError::InvalidArgument);
        }
        let ghost v = self.kernel_view();
        self.frames.freeze_to_sealing(f, Some(key), Some(version), write_ticket, Ghost(v))?;
        proof {
            Self::lemma_same_directory_preserves_state(
                &self.catalog,
                &old(self).frames,
                &self.frames,
                v,
                v,
            );
        }
        Ok(())
    }

    /// Freeze an idle `STATE_MUTABLE` frame into transient `STATE_SEALING` (`bound_key == None`)
    /// or return a transient parked `STATE_SEALING` frame back to `STATE_MUTABLE`.
    pub fn freeze_transient_to_sealing(&mut self, f: FrameId, write_ticket: Ticket) -> (r: Result<
        (),
        CoreError,
    >)
        requires
            old(self).well_formed(),
            old(self).timelines_spec().valid_ticket(write_ticket),
            write_ticket != Ticket::NONE && f.0 < old(self).frames_spec().metas_spec().len() ==> (
            old(self).frames_spec().frame(f).token is Some ==> (old(self).frames_spec().frame(
                f,
            ).frontier().last_writer matches Some(w) ==> (old(self).citations().contains(w) || old(
                self,
            ).timelines_spec().ticket_covers(write_ticket, w)))),
        ensures
            final(self).well_formed(),
            final(self).node_id_spec() == old(self).node_id_spec(),
            final(self).runtime_id() == old(self).runtime_id(),
            final(self).tiers_spec() == old(self).tiers_spec(),
            final(self).timelines_spec() == old(self).timelines_spec(),
            final(self).catalog_spec() == old(self).catalog_spec(),
            final(self).ledger_spec() == old(self).ledger_spec(),
            final(self).version_seq_start_spec() == old(self).version_seq_start_spec(),
            final(self).next_version_seq_spec() == old(self).next_version_seq_spec(),
            final(self).version_seq_limit_spec() == old(self).version_seq_limit_spec(),
            final(self).active_leases_spec() == old(self).active_leases_spec(),
            final(self).free_lease_slots_spec() == old(self).free_lease_slots_spec(),
            final(self).lease_generation_spec() == old(self).lease_generation_spec(),
            final(self).spec_spec() == old(self).spec_spec(),
            final(self).version_registry_spec() == old(self).version_registry_spec(),
            final(self).frames_spec().same_directory(&old(self).frames_spec()),
            final(self).frames_spec().preserves_in_flight(&old(self).frames_spec(), Some(f)),
            final(self).frames_spec().same_other_pins(&old(self).frames_spec(), None),
            final(self).frames_spec().preserves_fenced_leases(&old(self).frames_spec()),
            r.is_err() ==> *final(self) == *old(self),
            r.is_ok() ==> f.0 < old(self).frames_spec().metas_spec().len() && old(
                self,
            ).frames_spec().meta(f).state == STATE_MUTABLE && final(self).frames_spec().meta(
                f,
            ).state == STATE_SEALING && final(self).frames_spec().meta(f).token_checked_out()
                == old(self).frames_spec().meta(f).token_checked_out()
                && final(self).frames_spec().frame(f).token == old(self).frames_spec().frame(
                f,
            ).token && final(self).frames_spec().frame(f).bound_key is None
                && final(self).frames_spec().frame(f).bound_version is None,
    {
        let ghost v = self.kernel_view();
        self.frames.freeze_to_sealing(f, None, None, write_ticket, Ghost(v))?;
        proof {
            Self::lemma_same_directory_preserves_state(
                &self.catalog,
                &old(self).frames,
                &self.frames,
                v,
                v,
            );
        }
        Ok(())
    }

    pub fn unseal_transient_to_mut(&mut self, f: FrameId) -> (r: Result<(), CoreError>)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).node_id_spec() == old(self).node_id_spec(),
            final(self).runtime_id() == old(self).runtime_id(),
            final(self).tiers_spec() == old(self).tiers_spec(),
            final(self).timelines_spec() == old(self).timelines_spec(),
            final(self).catalog_spec() == old(self).catalog_spec(),
            final(self).ledger_spec() == old(self).ledger_spec(),
            final(self).version_seq_start_spec() == old(self).version_seq_start_spec(),
            final(self).next_version_seq_spec() == old(self).next_version_seq_spec(),
            final(self).version_seq_limit_spec() == old(self).version_seq_limit_spec(),
            final(self).active_leases_spec() == old(self).active_leases_spec(),
            final(self).free_lease_slots_spec() == old(self).free_lease_slots_spec(),
            final(self).lease_generation_spec() == old(self).lease_generation_spec(),
            final(self).spec_spec() == old(self).spec_spec(),
            final(self).version_registry_spec() == old(self).version_registry_spec(),
            final(self).frames_spec().same_directory(&old(self).frames_spec()),
            final(self).frames_spec().preserves_in_flight(&old(self).frames_spec(), Some(f)),
            final(self).frames_spec().same_other_pins(&old(self).frames_spec(), None),
            final(self).frames_spec().preserves_fenced_leases(&old(self).frames_spec()),
            r.is_err() ==> *final(self) == *old(self),
            r.is_ok() ==> f.0 < old(self).frames_spec().metas_spec().len() && old(
                self,
            ).frames_spec().meta(f).state == STATE_SEALING && !old(self).frames_spec().meta(
                f,
            ).token_checked_out() && old(self).frames_spec().frame(f).token is Some
                && final(self).frames_spec().meta(f).state == STATE_MUTABLE,
    {
        let ghost v = self.kernel_view();
        self.frames.unseal_transient_to_mut(f, Ghost(v))?;
        proof {
            assert(old(self).frames.valid_frame(f, v));
            Self::lemma_same_directory_preserves_state(
                &self.catalog,
                &old(self).frames,
                &self.frames,
                v,
                v,
            );
        }
        Ok(())
    }

    /// Release a parked `STATE_MUTABLE` frame (`token is Some`).
    /// Returns `Ok(true)` if retired immediately to `STATE_EMPTY`, or `Ok(false)` (`STATE_DRAINING`).
    pub fn free_mut(&mut self, f: FrameId, tier: TierId, fence_ticket: Ticket) -> (r: Result<
        bool,
        CoreError,
    >)
        requires
            old(self).well_formed(),
            f.0 < old(self).frames_spec().metas_spec().len(),
            old(self).frames_spec().frame(f).tier == tier,
            old(self).timelines_spec().valid_ticket(fence_ticket),
        ensures
            final(self).well_formed(),
            final(self).node_id_spec() == old(self).node_id_spec(),
            final(self).runtime_id() == old(self).runtime_id(),
            final(self).tiers_spec() == old(self).tiers_spec(),
            final(self).timelines_spec() == old(self).timelines_spec(),
            final(self).catalog_spec() == old(self).catalog_spec(),
            final(self).ledger_spec() == old(self).ledger_spec(),
            final(self).version_seq_start_spec() == old(self).version_seq_start_spec(),
            final(self).next_version_seq_spec() == old(self).next_version_seq_spec(),
            final(self).version_seq_limit_spec() == old(self).version_seq_limit_spec(),
            final(self).active_leases_spec() == old(self).active_leases_spec(),
            final(self).free_lease_slots_spec() == old(self).free_lease_slots_spec(),
            final(self).lease_generation_spec() == old(self).lease_generation_spec(),
            final(self).version_registry_spec() == old(self).version_registry_spec(),
            final(self).spec_spec() == old(self).spec_spec(),
            final(self).frames_spec().same_directory(&old(self).frames_spec()),
            final(self).frames_spec().preserves_in_flight(&old(self).frames_spec(), Some(f)),
            final(self).frames_spec().same_other_pins(&old(self).frames_spec(), None),
            final(self).frames_spec().preserves_fenced_leases(&old(self).frames_spec()),
            r.is_err() ==> *final(self) == *old(self),
            r.is_ok() ==> old(self).frames_spec().meta(f).state == STATE_MUTABLE && old(
                self,
            ).frames_spec().frame(f).token is Some,
            r == Ok(true) ==> final(self).frames_spec().meta(f).state == STATE_EMPTY
                && final(self).frames_spec().meta(f).queued(),
            r == Ok(false) ==> final(self).frames_spec().meta(f).state == STATE_DRAINING
                && !final(self).frames_spec().meta(f).queued() && final(self).frames_spec().frame(
                f,
            ).token is Some,
    {
        let ghost v = self.kernel_view();
        proof {
            assert(self.frames.valid_frame(f, v));
        }
        let reclaimed = self.frames.free_mut(f, tier, &self.timelines, fence_ticket, Ghost(v))?;
        proof {
            Self::lemma_same_directory_preserves_state(
                &self.catalog,
                &old(self).frames,
                &self.frames,
                v,
                v,
            );
        }
        Ok(reclaimed)
    }

    /// Release a parked `STATE_SEALING` frame (`token is Some`).
    pub fn free_in_flight_parked(&mut self, f: FrameId, tier: TierId, fence_ticket: Ticket) -> (r:
        Result<bool, CoreError>)
        requires
            old(self).well_formed(),
            f.0 < old(self).frames_spec().metas_spec().len(),
            old(self).frames_spec().frame(f).tier == tier,
            old(self).timelines_spec().valid_ticket(fence_ticket),
        ensures
            final(self).well_formed(),
            final(self).node_id_spec() == old(self).node_id_spec(),
            final(self).runtime_id() == old(self).runtime_id(),
            final(self).tiers_spec() == old(self).tiers_spec(),
            final(self).timelines_spec() == old(self).timelines_spec(),
            final(self).catalog_spec() == old(self).catalog_spec(),
            final(self).ledger_spec() == old(self).ledger_spec(),
            final(self).version_seq_start_spec() == old(self).version_seq_start_spec(),
            final(self).next_version_seq_spec() == old(self).next_version_seq_spec(),
            final(self).version_seq_limit_spec() == old(self).version_seq_limit_spec(),
            final(self).active_leases_spec() == old(self).active_leases_spec(),
            final(self).free_lease_slots_spec() == old(self).free_lease_slots_spec(),
            final(self).lease_generation_spec() == old(self).lease_generation_spec(),
            final(self).version_registry_spec() == old(self).version_registry_spec(),
            final(self).spec_spec() == old(self).spec_spec(),
            final(self).frames_spec().same_directory(&old(self).frames_spec()),
            final(self).frames_spec().preserves_in_flight(&old(self).frames_spec(), Some(f)),
            final(self).frames_spec().same_other_pins(&old(self).frames_spec(), None),
            final(self).frames_spec().preserves_fenced_leases(&old(self).frames_spec()),
            r.is_err() ==> *final(self) == *old(self),
            r.is_ok() == (old(self).frames_spec().meta(f).state == STATE_SEALING && !old(
                self,
            ).frames_spec().meta(f).queued() && !old(self).frames_spec().meta(f).reserved() && !old(
                self,
            ).frames_spec().meta(f).token_checked_out()),
            r.is_ok() ==> old(self).frames_spec().frame(f).token is Some,
            r == Ok(true) ==> final(self).frames_spec().meta(f).state == STATE_EMPTY
                && final(self).frames_spec().meta(f).queued(),
            r == Ok(false) ==> final(self).frames_spec().meta(f).state == STATE_DRAINING
                && !final(self).frames_spec().meta(f).queued() && final(self).frames_spec().frame(
                f,
            ).token is Some,
    {
        let ghost v = self.kernel_view();
        proof {
            assert(self.frames.valid_frame(f, v));
        }
        let reclaimed = self.frames.free_in_flight_parked(
            f,
            tier,
            &self.timelines,
            fence_ticket,
            Ghost(v),
        )?;
        proof {
            Self::lemma_same_directory_preserves_state(
                &self.catalog,
                &old(self).frames,
                &self.frames,
                v,
                v,
            );
        }
        Ok(reclaimed)
    }

    /// Return a checked-out `SlotToken` from `STATE_MUTABLE` or `STATE_SEALING` when
    /// freeing/cancelling an in-flight transfer, moving to `STATE_EMPTY` or `STATE_DRAINING`.
    pub fn free_in_flight_checked_out(
        &mut self,
        f: FrameId,
        tier: TierId,
        fence_ticket: Ticket,
        Tracked(tok): Tracked<SlotToken>,
    ) -> (reclaimed: bool)
        requires
            old(self).well_formed(),
            f.0 < old(self).frames_spec().metas_spec().len(),
            FrameTable::is_in_flight_state(old(self).frames_spec().meta(f).state),
            old(self).frames_spec().frame(f).tier == tier,
            !old(self).frames_spec().meta(f).queued(),
            !old(self).frames_spec().meta(f).reserved(),
            old(self).frames_spec().meta(f).token_checked_out(),
            old(self).frames_spec().frame(f).token is None,
            old(self).timelines_spec().valid_ticket(fence_ticket),
            slot_is_owned(tok, old(self).instance_id(), old(self).frames_spec().frame(f).slot.loc),
            write_admitted(slot_frontier(tok), old(self).citations()),
        ensures
            final(self).well_formed(),
            final(self).node_id_spec() == old(self).node_id_spec(),
            final(self).runtime_id() == old(self).runtime_id(),
            final(self).tiers_spec() == old(self).tiers_spec(),
            final(self).timelines_spec() == old(self).timelines_spec(),
            final(self).catalog_spec() == old(self).catalog_spec(),
            final(self).ledger_spec() == old(self).ledger_spec(),
            final(self).version_seq_start_spec() == old(self).version_seq_start_spec(),
            final(self).next_version_seq_spec() == old(self).next_version_seq_spec(),
            final(self).version_seq_limit_spec() == old(self).version_seq_limit_spec(),
            final(self).active_leases_spec() == old(self).active_leases_spec(),
            final(self).free_lease_slots_spec() == old(self).free_lease_slots_spec(),
            final(self).lease_generation_spec() == old(self).lease_generation_spec(),
            final(self).version_registry_spec() == old(self).version_registry_spec(),
            final(self).spec_spec() == old(self).spec_spec(),
            final(self).frames_spec().same_directory(&old(self).frames_spec()),
            final(self).frames_spec().same_layout(&old(self).frames_spec()),
            final(self).frames_spec().same_other_pins(&old(self).frames_spec(), None),
            final(self).frames_spec().preserves_fenced_leases(&old(self).frames_spec()),
            final(self).frames_spec().preserves_in_flight(&old(self).frames_spec(), Some(f)),
            final(self).frames_spec().frame(f).token == Some(tok),
            reclaimed ==> final(self).frames_spec().meta(f).state == STATE_EMPTY
                && final(self).frames_spec().meta(f).queued(),
            !reclaimed ==> final(self).frames_spec().meta(f).state == STATE_DRAINING
                && !final(self).frames_spec().meta(f).queued() && !final(self).frames_spec().meta(
                f,
            ).token_checked_out(),
    {
        let ghost v = self.kernel_view();
        let reclaimed = self.frames.abort_checked_out_write(
            f,
            tier,
            &self.timelines,
            fence_ticket,
            Tracked(tok),
            Ghost(v),
        );
        proof {
            Self::lemma_same_directory_preserves_state(
                &self.catalog,
                &old(self).frames,
                &self.frames,
                v,
                v,
            );
        }
        reclaimed
    }

    /// Re-install the checked-out `SlotToken` and publish `handle.frame` into the
    /// catalog in one atomic transaction.
    pub fn finish_write(
        &mut self,
        handle: WriteHandle,
        Tracked(tok): Tracked<SlotToken>,
        writer_ticket: Ticket,
        Ghost(cert): Ghost<ValueCertificate>,
    )
        requires
            old(self).well_formed(),
            handle.frame.0 < old(self).frames_spec().metas_spec().len(),
            old(self).frames_spec().meta(handle.frame).state == STATE_SEALING,
            !old(self).frames_spec().meta(handle.frame).queued(),
            !old(self).frames_spec().meta(handle.frame).reserved(),
            old(self).frames_spec().frame(handle.frame).token is None,
            old(self).frames_spec().frame(handle.frame).bound_key is Some,
            old(self).frames_spec().frame(handle.frame).bound_version is Some,
            old(self).frames_spec().frame(handle.frame).slot == handle.slot@,
            slot_is_owned(tok, old(self).instance_id(), handle.slot@.loc),
            slot_frontier(tok).readers.subset_of(old(self).citations()),
            slot_frontier(tok).last_writer == Some(cert.writer),
            old(self).frames_spec().versions_spec()@.contains_key(
                old(self).frames_spec().frame(handle.frame).bound_version.unwrap(),
            ) ==> old(self).frames_spec().versions_spec()@[old(self).frames_spec().frame(
                handle.frame,
            ).bound_version.unwrap()] == cert.bytes,
            old(self).frames_spec().frame(handle.frame).bound_version.unwrap().origin_node != old(
                self,
            ).node_id_spec() || old(self).frames_spec().frame(
                handle.frame,
            ).bound_version.unwrap().seq < old(self).next_version_seq_spec() || old(
                self,
            ).frames_spec().frame(handle.frame).bound_version.unwrap().seq >= old(
                self,
            ).version_seq_limit_spec(),
            cert.slot == handle.slot@,
            cert.bytes.len() == cert.slot.slot_len,
            old(self).timelines_spec().issued(
                writer_ticket.timeline_id(),
                writer_ticket.sequence(),
            ),
            writer_ticket != Ticket::NONE,
            cert.writer == old(self).timelines_spec().events_spec()@[(
                writer_ticket.timeline_id(),
                writer_ticket.sequence(),
            )],
            replica_valid(old(self).ledger_spec()@, old(self).node(), cert),
            old(self).citations().contains(cert.writer),
        ensures
            final(self).well_formed(),
            old(self).spec_spec()@.versions_monotonic(final(self).spec_spec()@),
            final(self).spec_spec()@.versions == old(self).spec_spec()@.versions.insert(
                old(self).frames_spec().frame(handle.frame).bound_version.unwrap(),
                cert.bytes,
            ),
            final(self).spec_spec()@.catalog == old(self).spec_spec()@.catalog.insert(
                (
                    old(self).catalog_spec().tier_arena_spec(
                        old(self).frames_spec().frame(handle.frame).tier,
                    ),
                    old(self).frames_spec().frame(handle.frame).bound_key.unwrap(),
                ),
                old(self).frames_spec().frame(handle.frame).bound_version.unwrap(),
            ),
            final(self).frames_spec().meta(handle.frame).state == STATE_PUBLISHED,
            final(self).frames_spec().frame(handle.frame).bound_version == old(
                self,
            ).frames_spec().frame(handle.frame).bound_version,
            final(self).frames_spec().frame(handle.frame).cert == Some(cert),
            final(self).frames_spec().same_layout(&old(self).frames_spec()),
            final(self).frames_spec().preserves_in_flight(
                &old(self).frames_spec(),
                Some(handle.frame),
            ),
            final(self).frames_spec().preserves_fenced_leases(&old(self).frames_spec()),
            forall|g: FrameId|
                g != handle.frame && g.0 < old(self).frames_spec().metas_spec().len() ==> {
                    &&& (#[trigger] final(self).frames_spec().frame(g)) == old(
                        self,
                    ).frames_spec().frame(g)
                    &&& final(self).frames_spec().meta(g).active_fenced_leases == old(
                        self,
                    ).frames_spec().meta(g).active_fenced_leases
                },
            final(self).catalog_spec().slot(
                ScopedKey::new(
                    old(self).catalog_spec().tier_arena_spec(
                        old(self).frames_spec().frame(handle.frame).tier,
                    ),
                    old(self).frames_spec().frame(handle.frame).bound_key.unwrap(),
                ),
                old(self).catalog_spec().tier_local_slot_spec(
                    old(self).frames_spec().frame(handle.frame).tier,
                ) as int,
            ) == Some(handle.frame),
            final(self).node_id_spec() == old(self).node_id_spec(),
            final(self).runtime_id() == old(self).runtime_id(),
            final(self).tiers_spec() == old(self).tiers_spec(),
            final(self).timelines_spec() == old(self).timelines_spec(),
            final(self).ledger_spec() == old(self).ledger_spec(),
            final(self).version_seq_start_spec() == old(self).version_seq_start_spec(),
            final(self).next_version_seq_spec() == old(self).next_version_seq_spec(),
            final(self).version_seq_limit_spec() == old(self).version_seq_limit_spec(),
            final(self).active_leases_spec() == old(self).active_leases_spec(),
            final(self).free_lease_slots_spec() == old(self).free_lease_slots_spec(),
            final(self).lease_generation_spec() == old(self).lease_generation_spec(),
            final(self).version_registry_spec() == old(self).version_registry_spec(),
    {
        let f = handle.frame;
        let ghost v = self.kernel_view();
        let ghost bound_key = self.frames.frame(f).bound_key.unwrap();
        let ghost bound_ver = self.frames.frame(f).bound_version.unwrap();
        let ghost arena = self.catalog.tier_arena_spec(self.frames.frame(f).tier);
        proof {
            assert(self.frames.valid_frame(f, v));
        }
        self.catalog.publish_frame_with_token(
            &mut self.frames,
            f,
            Tracked(tok),
            writer_ticket,
            Ghost(cert),
            Ghost(v),
        );
        proof {
            self.spec = Ghost(Self::service(&self.frames, &self.catalog));
            self.preserve_after_publish(*old(self), f, arena, bound_key, bound_ver, cert, v);
            assert(self.frames.valid_frame(f, v));
            assert(self.frames.meta(f).active_fenced_leases == old(self).frames.meta(
                f,
            ).active_fenced_leases);
        }
    }

    /// Re-install the checked-out `SlotToken` and publish `handle.frame` only if absent
    /// in the arena catalog, without clearing colder tiers' replicas.
    pub fn finish_write_if_absent(
        &mut self,
        handle: WriteHandle,
        Tracked(tok): Tracked<SlotToken>,
        writer_ticket: Ticket,
        Ghost(cert): Ghost<ValueCertificate>,
    ) -> (r: Result<(), FrameId>)
        requires
            old(self).well_formed(),
            handle.frame.0 < old(self).frames_spec().metas_spec().len(),
            old(self).frames_spec().meta(handle.frame).state == STATE_SEALING,
            !old(self).frames_spec().meta(handle.frame).queued(),
            !old(self).frames_spec().meta(handle.frame).reserved(),
            old(self).frames_spec().frame(handle.frame).token is None,
            old(self).frames_spec().frame(handle.frame).bound_key is Some,
            old(self).frames_spec().frame(handle.frame).bound_version is Some,
            old(self).frames_spec().frame(handle.frame).slot == handle.slot@,
            slot_is_owned(tok, old(self).instance_id(), handle.slot@.loc),
            slot_frontier(tok).readers.subset_of(old(self).citations()),
            slot_frontier(tok).last_writer == Some(cert.writer),
            old(self).frames_spec().versions_spec()@.contains_key(
                old(self).frames_spec().frame(handle.frame).bound_version.unwrap(),
            ) ==> old(self).frames_spec().versions_spec()@[old(self).frames_spec().frame(
                handle.frame,
            ).bound_version.unwrap()] == cert.bytes,
            old(self).frames_spec().frame(handle.frame).bound_version.unwrap().origin_node != old(
                self,
            ).node_id_spec() || old(self).frames_spec().frame(
                handle.frame,
            ).bound_version.unwrap().seq < old(self).next_version_seq_spec() || old(
                self,
            ).frames_spec().frame(handle.frame).bound_version.unwrap().seq >= old(
                self,
            ).version_seq_limit_spec(),
            cert.slot == handle.slot@,
            cert.bytes.len() == cert.slot.slot_len,
            old(self).timelines_spec().issued(
                writer_ticket.timeline_id(),
                writer_ticket.sequence(),
            ),
            writer_ticket != Ticket::NONE,
            cert.writer == old(self).timelines_spec().events_spec()@[(
                writer_ticket.timeline_id(),
                writer_ticket.sequence(),
            )],
            replica_valid(old(self).ledger_spec()@, old(self).node(), cert),
            old(self).citations().contains(cert.writer),
        ensures
            final(self).well_formed(),
            old(self).spec_spec()@.versions_monotonic(final(self).spec_spec()@),
            final(self).spec_spec()@.versions == old(self).spec_spec()@.versions.insert(
                old(self).frames_spec().frame(handle.frame).bound_version.unwrap(),
                cert.bytes,
            ),
            final(self).frames_spec().same_layout(&old(self).frames_spec()),
            final(self).frames_spec().preserves_in_flight(
                &old(self).frames_spec(),
                Some(handle.frame),
            ),
            final(self).frames_spec().preserves_fenced_leases(&old(self).frames_spec()),
            r.is_ok() ==> {
                &&& final(self).spec_spec()@.catalog == old(self).spec_spec()@.catalog.insert(
                    (
                        old(self).catalog_spec().tier_arena_spec(
                            old(self).frames_spec().frame(handle.frame).tier,
                        ),
                        old(self).frames_spec().frame(handle.frame).bound_key.unwrap(),
                    ),
                    old(self).frames_spec().frame(handle.frame).bound_version.unwrap(),
                )
                &&& final(self).frames_spec().meta(handle.frame).state == STATE_PUBLISHED
                &&& final(self).frames_spec().frame(handle.frame).cert == Some(cert)
            },
            r matches Err(_) ==> {
                &&& final(self).catalog_spec() == old(self).catalog_spec()
                &&& final(self).spec_spec()@.catalog == old(self).spec_spec()@.catalog
                &&& final(self).frames_spec().meta(handle.frame).state == STATE_DRAINING
            },
            final(self).node_id_spec() == old(self).node_id_spec(),
            final(self).runtime_id() == old(self).runtime_id(),
            final(self).tiers_spec() == old(self).tiers_spec(),
            final(self).timelines_spec() == old(self).timelines_spec(),
            final(self).ledger_spec() == old(self).ledger_spec(),
            final(self).version_seq_start_spec() == old(self).version_seq_start_spec(),
            final(self).next_version_seq_spec() == old(self).next_version_seq_spec(),
            final(self).version_seq_limit_spec() == old(self).version_seq_limit_spec(),
            final(self).active_leases_spec() == old(self).active_leases_spec(),
            final(self).free_lease_slots_spec() == old(self).free_lease_slots_spec(),
            final(self).lease_generation_spec() == old(self).lease_generation_spec(),
            final(self).version_registry_spec() == old(self).version_registry_spec(),
    {
        let f = handle.frame;
        let ghost v = self.kernel_view();
        let ghost bound_key = self.frames.frame(f).bound_key.unwrap();
        let ghost bound_ver = self.frames.frame(f).bound_version.unwrap();
        let ghost arena = self.catalog.tier_arena_spec(self.frames.frame(f).tier);
        proof {
            assert(self.frames.valid_frame(f, v));
        }
        let res = self.catalog.publish_frame_with_token_if_absent(
            &mut self.frames,
            f,
            Tracked(tok),
            writer_ticket,
            Ghost(cert),
            Ghost(v),
        );
        proof {
            self.spec = Ghost(Self::service(&self.frames, &self.catalog));
            if res.is_ok() {
                self.preserve_after_publish(*old(self), f, arena, bound_key, bound_ver, cert, v);
            } else {
                self.preserve_after_dedup(*old(self), f, bound_ver, cert, v);
            }
        }
        res
    }

    /// Return a checked-out `SlotToken` on an aborted/failed write and move the
    /// frame back to `ready_queue`.
    pub fn abort_write(&mut self, handle: WriteHandle, Tracked(tok): Tracked<SlotToken>)
        requires
            old(self).well_formed(),
            handle.frame.0 < old(self).frames_spec().metas_spec().len(),
            old(self).frames_spec().meta(handle.frame).state == STATE_SEALING,
            old(self).frames_spec().frame(handle.frame).tier == handle.tier,
            old(self).frames_spec().frame(handle.frame).slot == handle.slot@,
            !old(self).frames_spec().meta(handle.frame).queued(),
            !old(self).frames_spec().meta(handle.frame).reserved(),
            old(self).frames_spec().meta(handle.frame).token_checked_out(),
            !old(self).frames_spec().meta(handle.frame).overflow(),
            forall|j: int|
                0 <= j < 4 ==> old(self).timelines_spec().retired(
                    #[trigger] old(self).frames_spec().meta(handle.frame).inline_read_tickets[j],
                ),
            old(self).frames_spec().frame(handle.frame).token is None,
            slot_is_owned(tok, old(self).instance_id(), handle.slot@.loc),
            write_admitted(slot_frontier(tok), old(self).citations()),
        ensures
            final(self).well_formed(),
            final(self).spec_spec() == old(self).spec_spec(),
            final(self).frames_spec().same_directory(&old(self).frames_spec()),
            final(self).frames_spec().same_layout(&old(self).frames_spec()),
            final(self).frames_spec().same_other_pins(&old(self).frames_spec(), None),
            final(self).frames_spec().preserves_fenced_leases(&old(self).frames_spec()),
            final(self).frames_spec().preserves_in_flight(
                &old(self).frames_spec(),
                Some(handle.frame),
            ),
            final(self).frames_spec().meta(handle.frame).state == STATE_EMPTY
                && final(self).frames_spec().meta(handle.frame).queued(),
            final(self).node_id_spec() == old(self).node_id_spec(),
            final(self).runtime_id() == old(self).runtime_id(),
            final(self).tiers_spec() == old(self).tiers_spec(),
            final(self).timelines_spec() == old(self).timelines_spec(),
            final(self).catalog_spec() == old(self).catalog_spec(),
            final(self).ledger_spec() == old(self).ledger_spec(),
            final(self).version_seq_start_spec() == old(self).version_seq_start_spec(),
            final(self).next_version_seq_spec() == old(self).next_version_seq_spec(),
            final(self).version_seq_limit_spec() == old(self).version_seq_limit_spec(),
            final(self).active_leases_spec() == old(self).active_leases_spec(),
            final(self).free_lease_slots_spec() == old(self).free_lease_slots_spec(),
            final(self).lease_generation_spec() == old(self).lease_generation_spec(),
            final(self).version_registry_spec() == old(self).version_registry_spec(),
    {
        let ghost v = self.kernel_view();
        let _reclaimed = self.frames.abort_checked_out_write(
            handle.frame,
            handle.tier,
            &self.timelines,
            Ticket::NONE,
            Tracked(tok),
            Ghost(v),
        );
        proof {
            Self::lemma_same_directory_preserves_state(
                &self.catalog,
                &old(self).frames,
                &self.frames,
                v,
                v,
            );
        }
    }

    /// Park a checked-out sealing frame back into `FrameTable` with its
    /// write ticket so async completion or sealing reads can proceed.
    pub fn park_write(
        &mut self,
        handle: WriteHandle,
        Tracked(tok): Tracked<SlotToken>,
        writer_ticket: Ticket,
    )
        requires
            old(self).well_formed(),
            handle.frame.0 < old(self).frames_spec().metas_spec().len(),
            old(self).frames_spec().meta(handle.frame).state == STATE_SEALING,
            !old(self).frames_spec().meta(handle.frame).queued(),
            !old(self).frames_spec().meta(handle.frame).reserved(),
            old(self).frames_spec().meta(handle.frame).token_checked_out(),
            old(self).frames_spec().frame(handle.frame).token is None,
            old(self).frames_spec().frame(handle.frame).slot == handle.slot@,
            old(self).timelines_spec().issued(
                writer_ticket.timeline_id(),
                writer_ticket.sequence(),
            ),
            writer_ticket != Ticket::NONE,
            slot_is_owned(tok, old(self).instance_id(), handle.slot@.loc),
            forall|r| #[trigger]
                slot_frontier(tok).readers.contains(r) ==> old(self).frames_spec().meta(
                    handle.frame,
                ).accounts(
                    old(self).frames_spec().ovf(handle.frame),
                    &old(self).timelines_spec(),
                    old(self).node(),
                    &old(self).ledger_spec()@,
                    r,
                ),
            slot_frontier(tok).last_writer matches Some(w) ==> old(self).citations().contains(w)
                || old(self).timelines_spec().ticket_covers(writer_ticket, w),
        ensures
            final(self).well_formed(),
            final(self).frames_spec().preserves_in_flight(
                &old(self).frames_spec(),
                Some(handle.frame),
            ),
            final(self).frames_spec().same_directory(&old(self).frames_spec()),
            final(self).frames_spec().same_other_pins(&old(self).frames_spec(), None),
            final(self).frames_spec().preserves_fenced_leases(&old(self).frames_spec()),
            final(self).frames_spec().meta(handle.frame).state == STATE_SEALING
                && !final(self).frames_spec().meta(handle.frame).queued()
                && !final(self).frames_spec().meta(handle.frame).reserved()
                && !final(self).frames_spec().meta(handle.frame).token_checked_out(),
            final(self).frames_spec().meta(handle.frame).last_write_ticket == writer_ticket,
            final(self).frames_spec().frame(handle.frame).tier == old(self).frames_spec().frame(
                handle.frame,
            ).tier,
            final(self).frames_spec().frame(handle.frame).slot == old(self).frames_spec().frame(
                handle.frame,
            ).slot,
            final(self).frames_spec().frame(handle.frame).bound_key == old(
                self,
            ).frames_spec().frame(handle.frame).bound_key,
            final(self).frames_spec().frame(handle.frame).bound_version == old(
                self,
            ).frames_spec().frame(handle.frame).bound_version,
            final(self).frames_spec().frame(handle.frame).token == Some(tok),
            final(self).node_id_spec() == old(self).node_id_spec(),
            final(self).runtime_id() == old(self).runtime_id(),
            final(self).tiers_spec() == old(self).tiers_spec(),
            final(self).timelines_spec() == old(self).timelines_spec(),
            final(self).catalog_spec() == old(self).catalog_spec(),
            final(self).ledger_spec() == old(self).ledger_spec(),
            final(self).version_seq_start_spec() == old(self).version_seq_start_spec(),
            final(self).next_version_seq_spec() == old(self).next_version_seq_spec(),
            final(self).version_seq_limit_spec() == old(self).version_seq_limit_spec(),
            final(self).active_leases_spec() == old(self).active_leases_spec(),
            final(self).free_lease_slots_spec() == old(self).free_lease_slots_spec(),
            final(self).lease_generation_spec() == old(self).lease_generation_spec(),
            final(self).spec_spec() == old(self).spec_spec(),
            final(self).version_registry_spec() == old(self).version_registry_spec(),
    {
        let ghost v = self.kernel_view();
        self.frames.park_in_flight_write(handle.frame, writer_ticket, Tracked(tok), Ghost(v));
        proof {
            Self::lemma_same_directory_preserves_state(
                &self.catalog,
                &old(self).frames,
                &self.frames,
                v,
                v,
            );
        }
    }

    pub fn publish_parked_write(
        &mut self,
        f: FrameId,
        writer_ticket: Ticket,
        Ghost(cert): Ghost<ValueCertificate>,
    )
        requires
            old(self).well_formed(),
            f.0 < old(self).frames_spec().metas_spec().len(),
            old(self).frames_spec().meta(f).state == STATE_SEALING,
            !old(self).frames_spec().meta(f).queued(),
            !old(self).frames_spec().meta(f).reserved(),
            !old(self).frames_spec().meta(f).token_checked_out(),
            old(self).frames_spec().frame(f).completed_writes(cert),
            old(self).frames_spec().frame(f).bound_key is Some,
            old(self).frames_spec().frame(f).bound_version is Some,
            old(self).frames_spec().versions_spec()@.contains_key(
                old(self).frames_spec().frame(f).bound_version.unwrap(),
            ) ==> old(self).frames_spec().versions_spec()@[old(self).frames_spec().frame(
                f,
            ).bound_version.unwrap()] == cert.bytes,
            old(self).frames_spec().frame(f).bound_version.unwrap().origin_node != old(
                self,
            ).node_id_spec() || old(self).frames_spec().frame(f).bound_version.unwrap().seq < old(
                self,
            ).next_version_seq_spec() || old(self).frames_spec().frame(f).bound_version.unwrap().seq
                >= old(self).version_seq_limit_spec(),
            cert.slot == old(self).frames_spec().frame(f).slot,
            cert.bytes.len() == cert.slot.slot_len,
            old(self).timelines_spec().issued(
                writer_ticket.timeline_id(),
                writer_ticket.sequence(),
            ),
            writer_ticket != Ticket::NONE,
            cert.writer == old(self).timelines_spec().events_spec()@[(
                writer_ticket.timeline_id(),
                writer_ticket.sequence(),
            )],
            replica_valid(old(self).ledger_spec()@, old(self).node(), cert),
            old(self).citations().contains(cert.writer),
        ensures
            final(self).well_formed(),
            old(self).spec_spec()@.versions_monotonic(final(self).spec_spec()@),
            final(self).spec_spec()@.versions == old(self).spec_spec()@.versions.insert(
                old(self).frames_spec().frame(f).bound_version.unwrap(),
                cert.bytes,
            ),
            final(self).spec_spec()@.catalog == old(self).spec_spec()@.catalog.insert(
                (
                    old(self).catalog_spec().tier_arena_spec(old(self).frames_spec().frame(f).tier),
                    old(self).frames_spec().frame(f).bound_key.unwrap(),
                ),
                old(self).frames_spec().frame(f).bound_version.unwrap(),
            ),
            final(self).frames_spec().meta(f).state == STATE_PUBLISHED,
            final(self).frames_spec().frame(f).cert == Some(cert),
            final(self).frames_spec().same_layout(&old(self).frames_spec()),
            final(self).frames_spec().preserves_in_flight(&old(self).frames_spec(), Some(f)),
            final(self).frames_spec().preserves_fenced_leases(&old(self).frames_spec()),
            final(self).catalog_spec().slot(
                ScopedKey::new(
                    old(self).catalog_spec().tier_arena_spec(old(self).frames_spec().frame(f).tier),
                    old(self).frames_spec().frame(f).bound_key.unwrap(),
                ),
                old(self).catalog_spec().tier_local_slot_spec(
                    old(self).frames_spec().frame(f).tier,
                ) as int,
            ) == Some(f),
            final(self).node_id_spec() == old(self).node_id_spec(),
            final(self).runtime_id() == old(self).runtime_id(),
            final(self).tiers_spec() == old(self).tiers_spec(),
            final(self).timelines_spec() == old(self).timelines_spec(),
            final(self).ledger_spec() == old(self).ledger_spec(),
            final(self).version_seq_start_spec() == old(self).version_seq_start_spec(),
            final(self).next_version_seq_spec() == old(self).next_version_seq_spec(),
            final(self).version_seq_limit_spec() == old(self).version_seq_limit_spec(),
            final(self).active_leases_spec() == old(self).active_leases_spec(),
            final(self).free_lease_slots_spec() == old(self).free_lease_slots_spec(),
            final(self).lease_generation_spec() == old(self).lease_generation_spec(),
            final(self).version_registry_spec() == old(self).version_registry_spec(),
    {
        let ghost v = self.kernel_view();
        let ghost bound_key = self.frames.frame(f).bound_key.unwrap();
        let ghost bound_ver = self.frames.frame(f).bound_version.unwrap();
        let ghost arena = self.catalog.tier_arena_spec(self.frames.frame(f).tier);
        proof {
            assert(self.frames.valid_frame(f, v));
        }
        self.catalog.publish_frame(&mut self.frames, f, writer_ticket, Ghost(cert), Ghost(v));
        proof {
            self.spec = Ghost(Self::service(&self.frames, &self.catalog));
            self.preserve_after_publish(*old(self), f, arena, bound_key, bound_ver, cert, v);
            assert(self.frames.valid_frame(f, v));
            assert(self.frames.meta(f).active_fenced_leases == old(self).frames.meta(
                f,
            ).active_fenced_leases);
        }
    }

    pub fn publish_parked_write_if_absent(
        &mut self,
        f: FrameId,
        writer_ticket: Ticket,
        Ghost(cert): Ghost<ValueCertificate>,
    ) -> (r: Result<(), FrameId>)
        requires
            old(self).well_formed(),
            f.0 < old(self).frames_spec().metas_spec().len(),
            old(self).frames_spec().meta(f).state == STATE_SEALING,
            !old(self).frames_spec().meta(f).queued(),
            !old(self).frames_spec().meta(f).reserved(),
            !old(self).frames_spec().meta(f).token_checked_out(),
            old(self).frames_spec().frame(f).completed_writes(cert),
            old(self).frames_spec().frame(f).bound_key is Some,
            old(self).frames_spec().frame(f).bound_version is Some,
            old(self).frames_spec().versions_spec()@.contains_key(
                old(self).frames_spec().frame(f).bound_version.unwrap(),
            ) ==> old(self).frames_spec().versions_spec()@[old(self).frames_spec().frame(
                f,
            ).bound_version.unwrap()] == cert.bytes,
            old(self).frames_spec().frame(f).bound_version.unwrap().origin_node != old(
                self,
            ).node_id_spec() || old(self).frames_spec().frame(f).bound_version.unwrap().seq < old(
                self,
            ).next_version_seq_spec() || old(self).frames_spec().frame(f).bound_version.unwrap().seq
                >= old(self).version_seq_limit_spec(),
            cert.slot == old(self).frames_spec().frame(f).slot,
            cert.bytes.len() == cert.slot.slot_len,
            old(self).timelines_spec().issued(
                writer_ticket.timeline_id(),
                writer_ticket.sequence(),
            ),
            writer_ticket != Ticket::NONE,
            cert.writer == old(self).timelines_spec().events_spec()@[(
                writer_ticket.timeline_id(),
                writer_ticket.sequence(),
            )],
            replica_valid(old(self).ledger_spec()@, old(self).node(), cert),
            old(self).citations().contains(cert.writer),
        ensures
            final(self).well_formed(),
            old(self).spec_spec()@.versions_monotonic(final(self).spec_spec()@),
            final(self).spec_spec()@.versions == old(self).spec_spec()@.versions.insert(
                old(self).frames_spec().frame(f).bound_version.unwrap(),
                cert.bytes,
            ),
            final(self).frames_spec().same_layout(&old(self).frames_spec()),
            final(self).frames_spec().preserves_in_flight(&old(self).frames_spec(), Some(f)),
            final(self).frames_spec().preserves_fenced_leases(&old(self).frames_spec()),
            r.is_ok() ==> {
                &&& final(self).spec_spec()@.catalog == old(self).spec_spec()@.catalog.insert(
                    (
                        old(self).catalog_spec().tier_arena_spec(
                            old(self).frames_spec().frame(f).tier,
                        ),
                        old(self).frames_spec().frame(f).bound_key.unwrap(),
                    ),
                    old(self).frames_spec().frame(f).bound_version.unwrap(),
                )
                &&& final(self).frames_spec().meta(f).state == STATE_PUBLISHED
                &&& final(self).frames_spec().frame(f).cert == Some(cert)
            },
            r matches Err(_) ==> {
                &&& final(self).catalog_spec() == old(self).catalog_spec()
                &&& final(self).spec_spec()@.catalog == old(self).spec_spec()@.catalog
                &&& final(self).frames_spec().meta(f).state == STATE_DRAINING
            },
            final(self).node_id_spec() == old(self).node_id_spec(),
            final(self).runtime_id() == old(self).runtime_id(),
            final(self).tiers_spec() == old(self).tiers_spec(),
            final(self).timelines_spec() == old(self).timelines_spec(),
            final(self).ledger_spec() == old(self).ledger_spec(),
            final(self).version_seq_start_spec() == old(self).version_seq_start_spec(),
            final(self).next_version_seq_spec() == old(self).next_version_seq_spec(),
            final(self).version_seq_limit_spec() == old(self).version_seq_limit_spec(),
            final(self).active_leases_spec() == old(self).active_leases_spec(),
            final(self).free_lease_slots_spec() == old(self).free_lease_slots_spec(),
            final(self).lease_generation_spec() == old(self).lease_generation_spec(),
            final(self).version_registry_spec() == old(self).version_registry_spec(),
    {
        let ghost v = self.kernel_view();
        let ghost bound_key = self.frames.frame(f).bound_key.unwrap();
        let ghost bound_ver = self.frames.frame(f).bound_version.unwrap();
        let ghost arena = self.catalog.tier_arena_spec(self.frames.frame(f).tier);
        proof {
            assert(self.frames.valid_frame(f, v));
        }
        let res = self.catalog.publish_frame_if_absent(
            &mut self.frames,
            f,
            writer_ticket,
            Ghost(cert),
            Ghost(v),
        );
        proof {
            self.spec = Ghost(Self::service(&self.frames, &self.catalog));
            if res.is_ok() {
                self.preserve_after_publish(*old(self), f, arena, bound_key, bound_ver, cert, v);
            } else {
                self.preserve_after_dedup(*old(self), f, bound_ver, cert, v);
            }
        }
        res
    }

    pub fn abort_parked_write(&mut self, f: FrameId, tier: TierId)
        requires
            old(self).well_formed(),
            f.0 < old(self).frames_spec().metas_spec().len(),
            old(self).frames_spec().meta(f).state == STATE_SEALING,
            old(self).frames_spec().frame(f).tier == tier,
            !old(self).frames_spec().meta(f).queued(),
            !old(self).frames_spec().meta(f).reserved(),
            !old(self).frames_spec().meta(f).token_checked_out(),
            old(self).frames_spec().frame(f).writable(
                old(self).instance_id(),
                old(self).node(),
                &old(self).ledger_spec()@,
                ISet::empty(),
            ),
        ensures
            final(self).well_formed(),
            final(self).spec_spec() == old(self).spec_spec(),
            final(self).frames_spec().same_directory(&old(self).frames_spec()),
            final(self).frames_spec().same_other_pins(&old(self).frames_spec(), None),
            final(self).frames_spec().preserves_fenced_leases(&old(self).frames_spec()),
            final(self).frames_spec().preserves_in_flight(&old(self).frames_spec(), Some(f)),
            final(self).frames_spec().meta(f).state == STATE_EMPTY
                && final(self).frames_spec().meta(f).queued(),
            final(self).node_id_spec() == old(self).node_id_spec(),
            final(self).runtime_id() == old(self).runtime_id(),
            final(self).tiers_spec() == old(self).tiers_spec(),
            final(self).timelines_spec() == old(self).timelines_spec(),
            final(self).catalog_spec() == old(self).catalog_spec(),
            final(self).ledger_spec() == old(self).ledger_spec(),
            final(self).version_seq_start_spec() == old(self).version_seq_start_spec(),
            final(self).next_version_seq_spec() == old(self).next_version_seq_spec(),
            final(self).version_seq_limit_spec() == old(self).version_seq_limit_spec(),
            final(self).active_leases_spec() == old(self).active_leases_spec(),
            final(self).free_lease_slots_spec() == old(self).free_lease_slots_spec(),
            final(self).lease_generation_spec() == old(self).lease_generation_spec(),
            final(self).version_registry_spec() == old(self).version_registry_spec(),
    {
        let ghost v = self.kernel_view();
        self.frames.discard_observed_write(f, tier, Ghost(v));
        proof {
            Self::lemma_same_directory_preserves_state(
                &self.catalog,
                &old(self).frames,
                &self.frames,
                v,
                v,
            );
        }
    }

    proof fn preserve_after_publish(
        &self,
        before: Self,
        f: FrameId,
        arena: ArenaId,
        bound_key: ObjectKey,
        bound_ver: VersionId,
        cert: ValueCertificate,
        v: KernelView,
    )
        requires
            before.well_formed(),
            v == before.kernel_view(),
            f.0 < before.frames.metas.len(),
            before.frames.meta(f).state == STATE_SEALING,
            before.frames.frame(f).bound_key == Some(bound_key),
            before.frames.frame(f).bound_version == Some(bound_ver),
            arena == before.catalog.tier_arena_spec(before.frames.frame(f).tier),
            bound_ver.origin_node != before.node_id || bound_ver.seq < before.next_version_seq
                || bound_ver.seq >= before.version_seq_limit,
            before.frames.versions_spec()@.contains_key(bound_ver)
                ==> before.frames.versions_spec()@[bound_ver] == cert.bytes,
            cert.bytes.len() == before.frames.tier_frame_size(before.frames.frame(f).tier),
            replica_valid(before.ledger@, before.node(), cert),
            before.citations().contains(cert.writer),
            self.node_id == before.node_id,
            self.tiers == before.tiers,
            self.timelines == before.timelines,
            self.ledger == before.ledger,
            self.version_seq_start == before.version_seq_start,
            self.next_version_seq == before.next_version_seq,
            self.version_seq_limit == before.version_seq_limit,
            self.active_leases == before.active_leases,
            self.free_lease_slots == before.free_lease_slots,
            self.lease_generation == before.lease_generation,
            self.version_registry == before.version_registry,
            self.version_registry_enabled == before.version_registry_enabled,
            self.spec@ == Self::service(&self.frames, &self.catalog),
            self.frames.consistent(v),
            self.catalog.well_formed(&self.frames),
            self.catalog.tier_slots_spec() == before.catalog.tier_slots_spec(),
            self.frames.num_tiers == before.frames.num_tiers,
            self.frames.frame_size == before.frames.frame_size,
            self.frames.tier_frame_sizes == before.frames.tier_frame_sizes,
            self.frames.metas.len() == before.frames.metas.len(),
            self.frames.versions_spec()@ == before.frames.versions_spec()@.insert(
                bound_ver,
                cert.bytes,
            ),
            self.frames.meta(f).state == STATE_PUBLISHED,
            self.frames.frame(f).cert == Some(cert),
            self.frames.frame(f).bound_version == Some(bound_ver),
            self.frames.frame(f).local_shares == before.frames.frame(f).local_shares,
            self.catalog.view().contains_key(ScopedKey::new(arena, bound_key)),
            self.catalog.view()[ScopedKey::new(arena, bound_key)].version_spec() == bound_ver,
            forall|other: ScopedKey|
                other != ScopedKey::new(arena, bound_key)
                    ==> #[trigger] self.catalog.view().contains_key(other)
                    == before.catalog.view().contains_key(other) && (
                before.catalog.view().contains_key(other) ==> self.catalog.view()[other]
                    == before.catalog.view()[other]),
            forall|g: FrameId|
                g != f && g.0 < before.frames.metas.len() ==> (#[trigger] self.frames.frame(g))
                    == before.frames.frame(g) && (self.frames.published(g).is_some()
                    ==> self.frames.published(g) == before.frames.published(g)),
        ensures
            self.well_formed(),
            before.spec@.versions_monotonic(self.spec@),
            self.spec@.versions == before.spec@.versions.insert(bound_ver, cert.bytes),
            self.spec@.catalog == before.spec@.catalog.insert((arena, bound_key), bound_ver),
    {
        assert(before.frames.valid_frame(f, v));
        ServiceSpec::insert_version(
            self.frames.frame_size as nat,
            before.frames.versions_spec()@,
            bound_ver,
            cert.bytes,
        );
        Self::lemma_service_well_formed(&self.frames, &self.catalog, v);
        assert(self.tiers_valid()) by {
            assert forall|i: int|
                0 <= i < self.tiers.len() implies #[trigger] self.catalog.tier_slot_spec(i)
                == before.catalog.tier_slot_spec(i) by {};
        }
        Self::lemma_same_arena_frame_sizes(
            &self.frames,
            &self.catalog,
            &before.frames,
            &before.catalog,
        );
        assert(self.spec@.catalog =~= before.spec@.catalog.insert((arena, bound_key), bound_ver));
        assert(before.spec@.versions.submap_of(self.spec@.versions));
        assert forall|g: FrameId|
            g.0 < self.frames.metas.len() && (#[trigger] self.frames.meta(g)).state
                == STATE_PUBLISHED implies {
            let fg = self.frames.frame(g);
            fg.cert matches Some(c) && {
                &&& replica_valid(v.ledger, v.node, c)
                &&& event_succeeded(v.ledger, v.node, c.writer)
                &&& v.ledger.citations(v.node).contains(c.writer)
                &&& fg.bound_version matches Some(ver)
                &&& self.frames.versions_spec()@.contains_key(ver)
                &&& self.frames.versions_spec()@[ver] == c.bytes
            }
        } by {
            if g != f {
                assert(self.frames.published(g) == before.frames.published(g));
                assert(before.frames.meta(g).state == STATE_PUBLISHED);
                assert(before.frames.valid_frame(g, v));
                let ver = self.frames.frame(g).bound_version.unwrap();
                assert(before.frames.versions_spec()@.contains_key(ver));
                assert(self.frames.versions_spec()@[ver] == before.frames.versions_spec()@[ver]);
            }
        }
        assert forall|s: int|
            0 <= s < self.active_leases.len() implies match #[trigger] self.active_leases[s] {
            None => self.free_lease_slots@.contains(s as u32),
            Some(lease) => {
                &&& !self.free_lease_slots@.contains(s as u32)
                &&& lease.handle.slot as int == s
                &&& 1 <= lease.handle.generation <= self.lease_generation
                &&& lease.handle.frame.0 < self.frames.metas.len()
                &&& self.frames.frame(lease.handle.frame).local_shares.contains_key(lease.share@)
                &&& (lease.internal ==> self.frames.frame(lease.handle.frame).cert is Some)
            },
        } by {
            if let Some(lease) = self.active_leases[s] {
                if lease.handle.frame == f {
                    assert(before.frames.frame(f).local_shares.contains_key(lease.share@));
                }
            }
        }
    }

    proof fn preserve_after_dedup(
        &self,
        before: Self,
        f: FrameId,
        bound_ver: VersionId,
        cert: ValueCertificate,
        v: KernelView,
    )
        requires
            before.well_formed(),
            v == before.kernel_view(),
            f.0 < before.frames.metas.len(),
            before.frames.meta(f).state == STATE_SEALING,
            before.frames.frame(f).bound_version == Some(bound_ver),
            bound_ver.origin_node != before.node_id || bound_ver.seq < before.next_version_seq
                || bound_ver.seq >= before.version_seq_limit,
            before.frames.versions_spec()@.contains_key(bound_ver)
                ==> before.frames.versions_spec()@[bound_ver] == cert.bytes,
            cert.bytes.len() == before.frames.tier_frame_size(before.frames.frame(f).tier),
            self.node_id == before.node_id,
            self.tiers == before.tiers,
            self.timelines == before.timelines,
            self.catalog == before.catalog,
            self.ledger == before.ledger,
            self.version_seq_start == before.version_seq_start,
            self.next_version_seq == before.next_version_seq,
            self.version_seq_limit == before.version_seq_limit,
            self.active_leases == before.active_leases,
            self.free_lease_slots == before.free_lease_slots,
            self.lease_generation == before.lease_generation,
            self.version_registry == before.version_registry,
            self.version_registry_enabled == before.version_registry_enabled,
            self.spec@ == Self::service(&self.frames, &self.catalog),
            self.frames.consistent(v),
            self.catalog.well_formed(&self.frames),
            self.frames.num_tiers == before.frames.num_tiers,
            self.frames.frame_size == before.frames.frame_size,
            self.frames.tier_frame_sizes == before.frames.tier_frame_sizes,
            self.frames.metas.len() == before.frames.metas.len(),
            self.frames.versions_spec()@ == before.frames.versions_spec()@.insert(
                bound_ver,
                cert.bytes,
            ),
            self.frames.meta(f).state == STATE_DRAINING,
            self.frames.frame(f).local_shares == before.frames.frame(f).local_shares,
            forall|g: FrameId|
                g != f && g.0 < before.frames.metas.len() ==> (#[trigger] self.frames.frame(g))
                    == before.frames.frame(g) && self.frames.meta(g) == before.frames.meta(g),
        ensures
            self.well_formed(),
            before.spec@.versions_monotonic(self.spec@),
            self.spec@.versions == before.spec@.versions.insert(bound_ver, cert.bytes),
            self.spec@.catalog == before.spec@.catalog,
    {
        assert(before.frames.valid_frame(f, v));
        ServiceSpec::insert_version(
            self.frames.frame_size as nat,
            before.frames.versions_spec()@,
            bound_ver,
            cert.bytes,
        );
        Self::lemma_service_well_formed(&self.frames, &self.catalog, v);
        assert(self.tiers_valid()) by {
            assert forall|i: int|
                0 <= i < self.tiers.len() implies #[trigger] self.catalog.tier_slot_spec(i)
                == before.catalog.tier_slot_spec(i) by {};
        }
        Self::lemma_same_arena_frame_sizes(
            &self.frames,
            &self.catalog,
            &before.frames,
            &before.catalog,
        );
        assert(self.spec@.catalog =~= before.spec@.catalog);
        assert(before.spec@.versions.submap_of(self.spec@.versions));
        assert forall|g: FrameId|
            g.0 < self.frames.metas.len() && (#[trigger] self.frames.meta(g)).state
                == STATE_PUBLISHED implies {
            let fg = self.frames.frame(g);
            fg.cert matches Some(c) && {
                &&& replica_valid(v.ledger, v.node, c)
                &&& event_succeeded(v.ledger, v.node, c.writer)
                &&& v.ledger.citations(v.node).contains(c.writer)
                &&& fg.bound_version matches Some(ver)
                &&& self.frames.versions_spec()@.contains_key(ver)
                &&& self.frames.versions_spec()@[ver] == c.bytes
            }
        } by {
            assert(g != f);
            assert(before.frames.meta(g).state == STATE_PUBLISHED);
            assert(before.frames.valid_frame(g, v));
            let ver = self.frames.frame(g).bound_version.unwrap();
            assert(before.frames.versions_spec()@.contains_key(ver));
            assert(self.frames.versions_spec()@[ver] == before.frames.versions_spec()@[ver]);
        }
        assert forall|s: int|
            0 <= s < self.active_leases.len() implies match #[trigger] self.active_leases[s] {
            None => self.free_lease_slots@.contains(s as u32),
            Some(lease) => {
                &&& !self.free_lease_slots@.contains(s as u32)
                &&& lease.handle.slot as int == s
                &&& 1 <= lease.handle.generation <= self.lease_generation
                &&& lease.handle.frame.0 < self.frames.metas.len()
                &&& self.frames.frame(lease.handle.frame).local_shares.contains_key(lease.share@)
                &&& (lease.internal ==> self.frames.frame(lease.handle.frame).cert is Some)
            },
        } by {
            if let Some(lease) = self.active_leases[s] {
                if lease.handle.frame == f {
                    assert(before.frames.frame(f).local_shares.contains_key(lease.share@));
                }
            }
        }
    }
}

} // verus!
