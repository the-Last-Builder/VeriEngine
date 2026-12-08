#![cfg_attr(verus_only, verifier::loop_isolation(false))]
use super::*;

verus! {

broadcast use {
    vstd::map::group_map_lemmas,
    vstd::imap::group_imap_lemmas,
    vstd::iset::group_iset_lemmas,
};

impl CacheCore {
    pub fn lookup_best(&self, arena: ArenaId, key: ObjectKey, priority: &[TierId]) -> (r: Option<
        (FrameId, TierId, VersionId),
    >)
        requires
            self.well_formed(),
        ensures
            r matches Some((f, tier, version)) ==> {
                let scoped = ScopedKey::new(arena, key);
                &&& tier.valid(self.tiers_spec().len())
                &&& self.catalog_spec().tier_arena_spec(tier) == arena
                &&& f.0 < self.frames_spec().metas_spec().len()
                &&& self.frames_spec().meta(f).state == STATE_PUBLISHED
                &&& self.frames_spec().frame(f).tier == tier
                &&& self.frames_spec().frame(f).bound_key == Some(key)
                &&& self.frames_spec().frame(f).bound_version == Some(version)
                &&& self.catalog_spec().slot(
                    scoped,
                    self.catalog_spec().tier_local_slot_spec(tier) as int,
                ) == Some(f)
                &&& self.spec_spec()@.catalog.contains_key((arena, key))
                    && self.spec_spec()@.catalog[(arena, key)] == version
                &&& exists|idx: int|
                    0 <= idx < priority.len() && #[trigger] priority[idx] == tier && forall|
                        prev: int,
                    |
                        0 <= prev < idx && (#[trigger] priority[prev]).valid(
                            self.tiers_spec().len(),
                        ) && self.catalog_spec().tier_arena_spec(priority[prev]) == arena
                            ==> self.catalog_spec().slot(
                            scoped,
                            self.catalog_spec().tier_local_slot_spec(priority[prev]) as int,
                        ).is_none()
            },
            r.is_none() ==> forall|idx: int|
                0 <= idx < priority.len() && (#[trigger] priority[idx]).valid(
                    self.tiers_spec().len(),
                ) && self.catalog_spec().tier_arena_spec(priority[idx]) == arena
                    ==> self.catalog_spec().slot(
                    ScopedKey::new(arena, key),
                    self.catalog_spec().tier_local_slot_spec(priority[idx]) as int,
                ).is_none(),
    {
        let res = self.catalog.best_replica(arena, key, priority);
        proof {
            if let Some((f, tier, _version)) = res {
                let scoped = ScopedKey::new(arena, key);
                let ls = self.catalog.tier_local_slot_spec(tier) as int;
                assert(self.catalog.slot(scoped, ls) == Some(f));
                assert(self.frames.frame(f).tier.index() == tier.index());
                assert(self.frames.frame(f).tier == tier);
                assert(self.spec@.catalog.contains_key((arena, key)));
            }
        }
        res
    }

    pub fn lookup_tier(&self, key: ObjectKey, tier: TierId) -> (r: Option<(FrameId, VersionId)>)
        requires
            self.well_formed(),
        ensures
            r matches Some((f, version)) ==> {
                let arena = self.catalog_spec().tier_arena_spec(tier);
                let ls = self.catalog_spec().tier_local_slot_spec(tier) as int;
                let scoped = ScopedKey::new(arena, key);
                &&& tier.valid(self.tiers_spec().len())
                &&& f.0 < self.frames_spec().metas_spec().len()
                &&& self.frames_spec().meta(f).state == STATE_PUBLISHED
                &&& self.frames_spec().frame(f).tier == tier
                &&& self.frames_spec().frame(f).bound_key == Some(key)
                &&& self.frames_spec().frame(f).bound_version == Some(version)
                &&& self.catalog_spec().slot(scoped, ls) == Some(f)
                &&& self.spec_spec()@.catalog.contains_key((arena, key))
                    && self.spec_spec()@.catalog[(arena, key)] == version
            },
            r.is_none() == (!tier.valid(self.tiers_spec().len()) || self.catalog_spec().slot(
                ScopedKey::new(self.catalog_spec().tier_arena_spec(tier), key),
                self.catalog_spec().tier_local_slot_spec(tier) as int,
            ).is_none()),
    {
        if tier.as_index() >= self.tiers.len() {
            return None;
        }
        match self.catalog.lookup_tier(key, tier) {
            Some((version, f)) => {
                proof {
                    let arena = self.catalog.tier_arena_spec(tier);
                    let ls = self.catalog.tier_local_slot_spec(tier) as int;
                    let scoped = ScopedKey::new(arena, key);
                    assert(self.catalog.slot(scoped, ls) == Some(f));
                    assert(self.frames.frame(f).tier.index() == tier.index());
                    assert(self.frames.frame(f).tier == tier);
                    assert(self.spec@.catalog.contains_key((arena, key)));
                }
                Some((f, version))
            },
            None => None,
        }
    }

    pub fn evict_frame(&mut self, f: FrameId) -> (r: Result<(), CoreError>)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            old(self).spec_spec()@.versions_monotonic(final(self).spec_spec()@),
            final(self).spec_spec()@.versions == old(self).spec_spec()@.versions,
            final(self).spec_spec()@.arena_frame_sizes == old(self).spec_spec()@.arena_frame_sizes,
            final(self).spec_spec()@.catalog.submap_of(old(self).spec_spec()@.catalog),
            final(self).frames_spec().same_layout(&old(self).frames_spec()),
            final(self).frames_spec().preserves_in_flight(&old(self).frames_spec(), None),
            final(self).frames_spec().preserves_fenced_leases(&old(self).frames_spec()),
            final(self).node_id_spec() == old(self).node_id_spec(),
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
            r.is_ok() == (f.0 < old(self).frames_spec().metas_spec().len() && old(
                self,
            ).frames_spec().meta(f).state == STATE_PUBLISHED),
            r.is_ok() ==> final(self).frames_spec().meta(f).state == STATE_DRAINING,
            r.is_err() ==> r == Err(CoreError::StaleReplica) && *final(self) == *old(self),
    {
        let ghost v = self.kernel_view();
        self.catalog.evict_frame(&mut self.frames, f, Ghost(v))?;
        proof {
            self.spec = Ghost(Self::service(&self.frames, &self.catalog));
            assert(self.spec@.catalog.submap_of(old(self).spec@.catalog)) by {
                assert forall|k: (ArenaId, ObjectKey)| #[trigger]
                    self.spec@.catalog.contains_key(k) implies old(self).spec@.catalog.contains_key(
                    k,
                ) && self.spec@.catalog[k] == old(self).spec@.catalog[k] by {
                    let scoped = ScopedKey::new(k.0, k.1);
                    assert(self.catalog.view().contains_key(scoped));
                    assert(old(self).catalog.view().contains_key(scoped));
                }
            }
            assert(self.tiers_valid()) by {
                assert forall|i: int|
                    0 <= i < self.tiers.len() implies #[trigger] self.catalog.tier_slot_spec(i)
                    == old(self).catalog.tier_slot_spec(i) by {};
                assert forall|i: int, j: int|
                    0 <= i < self.tiers.len() && 0 <= j < self.tiers.len() && self.tiers[i].arena
                        == self.tiers[j].arena implies (
                #[trigger] self.frames.tier_frame_sizes_spec()[i]) == (
                #[trigger] self.frames.tier_frame_sizes_spec()[j]) by {
                    assert(self.frames.tier_frame_sizes_spec()[i] == old(
                        self,
                    ).frames.tier_frame_sizes_spec()[i]);
                    assert(self.frames.tier_frame_sizes_spec()[j] == old(
                        self,
                    ).frames.tier_frame_sizes_spec()[j]);
                }
            }
            Self::lemma_same_arena_frame_sizes(
                &self.frames,
                &self.catalog,
                &old(self).frames,
                &old(self).catalog,
            );
            self.spec@.restrict_directory(old(self).spec@);
            assert forall|g: FrameId|
                g.0 < self.frames.metas.len() && (#[trigger] self.frames.meta(g)).state
                    == STATE_PUBLISHED implies {
                let fg = self.frames.frame(g);
                fg.cert matches Some(cert) && {
                    &&& replica_valid(v.ledger, v.node, cert)
                    &&& event_succeeded(v.ledger, v.node, cert.writer)
                    &&& v.ledger.citations(v.node).contains(cert.writer)
                    &&& fg.bound_version matches Some(ver)
                    &&& self.frames.versions_spec()@.contains_key(ver)
                    &&& self.frames.versions_spec()@[ver] == cert.bytes
                }
            } by {
                assert(g != f);
                assert(old(self).frames.meta(g).state == STATE_PUBLISHED);
            }
        }
        Ok(())
    }

    pub fn reclaim_draining(&mut self, tier: TierId, budget: usize) -> (reclaimed: usize)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).spec_spec() == old(self).spec_spec(),
            final(self).node_id_spec() == old(self).node_id_spec(),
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
            final(self).frames_spec().same_directory(&old(self).frames_spec()),
            final(self).frames_spec().preserves_in_flight(&old(self).frames_spec(), None),
            final(self).frames_spec().same_other_pins(&old(self).frames_spec(), None),
            final(self).frames_spec().preserves_fenced_leases(&old(self).frames_spec()),
            reclaimed <= budget,
            !tier.valid(old(self).tiers_spec().len()) ==> reclaimed == 0 && *final(self) == *old(
                self,
            ),
            tier.valid(old(self).tiers_spec().len()) ==> {
                &&& final(self).frames_spec().ready_queue_spec()[tier.index() as int].len() == old(
                    self,
                ).frames_spec().ready_queue_spec()[tier.index() as int].len() + reclaimed
                &&& final(self).frames_spec().draining_queue_spec()[tier.index() as int].len()
                    + reclaimed == old(
                    self,
                ).frames_spec().draining_queue_spec()[tier.index() as int].len()
            },
    {
        if tier.as_index() >= self.tiers.len() {
            return 0;
        }
        let ghost v = self.kernel_view();
        let reclaimed = self.frames.reclaim_draining(&self.timelines, tier, budget, Ghost(v));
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

    pub fn reclaim_all_draining(&mut self) -> (total: usize)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).spec_spec() == old(self).spec_spec(),
            final(self).node_id_spec() == old(self).node_id_spec(),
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
            final(self).frames_spec().same_directory(&old(self).frames_spec()),
            final(self).frames_spec().preserves_in_flight(&old(self).frames_spec(), None),
            final(self).frames_spec().same_other_pins(&old(self).frames_spec(), None),
            final(self).frames_spec().preserves_fenced_leases(&old(self).frames_spec()),
    {
        let num_tiers = self.tiers.len();
        let mut total: usize = 0;
        let mut t: usize = 0;
        while t < num_tiers
            invariant
                t <= num_tiers,
                num_tiers == self.tiers.len(),
                self.well_formed(),
                self.spec == old(self).spec,
                self.node_id == old(self).node_id,
                self.tiers == old(self).tiers,
                self.timelines == old(self).timelines,
                self.catalog == old(self).catalog,
                self.ledger == old(self).ledger,
                self.version_seq_start == old(self).version_seq_start,
                self.next_version_seq == old(self).next_version_seq,
                self.version_seq_limit == old(self).version_seq_limit,
                self.active_leases == old(self).active_leases,
                self.free_lease_slots == old(self).free_lease_slots,
                self.lease_generation == old(self).lease_generation,
                self.version_registry == old(self).version_registry,
                self.frames.same_directory(&old(self).frames),
                self.frames.preserves_in_flight(&old(self).frames, None),
                self.frames.same_other_pins(&old(self).frames, None),
                self.frames.preserves_fenced_leases(&old(self).frames),
            decreases num_tiers - t,
        {
            let tier = self.tiers[t].id;
            let budget = self.frames.draining_queue[t].len();
            let reclaimed = self.reclaim_draining(tier, budget);
            total = total.saturating_add(reclaimed);
            t += 1;
        }
        total
    }
}

} // verus!
