#![cfg_attr(verus_only, verifier::loop_isolation(false))]
use super::*;
use crate::provenance::*;
#[cfg(verus_only)]
use foundation::{history::reachable, value::valid_run};
use transfer_core::context::*;

verus! {

impl Catalog {
    proof fn lemma_unlink_covers(
        before: &Catalog,
        after: &Catalog,
        before_frames: &FrameTable,
        after_frames: &FrameTable,
        f: FrameId,
        key: ScopedKey,
        local_slot: int,
        entry: CatalogEntry,
        some: bool,
        publishing: Option<FrameId>,
    )
        requires
            before.covers(before_frames, publishing),
            after.indexed(),
            after.num_tiers() == before.num_tiers(),
            after.tier_slots@ == before.tier_slots@,
            after_frames.num_tiers == before_frames.num_tiers,
            after_frames.metas.len() == before_frames.metas.len(),
            after_frames.ghosts == before_frames.ghosts,
            f.0 < before_frames.metas.len(),
            before_frames.meta(f).state == STATE_PUBLISHED,
            after_frames.meta(f).state == STATE_DRAINING,
            Some(f) != publishing,
            before_frames.frame(f).bound_key == Some(key.key),
            before_frames.frame(f).tier.valid(before.num_tiers()),
            before.tier_slot_spec(before_frames.frame(f).tier.index() as int) == (
                key.arena,
                local_slot as u8,
            ),
            0 <= local_slot < MAX_ARENA_SLOTS,
            forall|g: FrameId|
                g != f && g.0 < before_frames.metas.len() ==> #[trigger] after_frames.meta(g)
                    == before_frames.meta(g),
            before.view().contains_key(key),
            entry.version_packed == before.view()[key].version_packed,
            entry.slots[local_slot].is_none(),
            forall|u: int|
                0 <= u < MAX_ARENA_SLOTS && u != local_slot ==> (#[trigger] entry.slots[u])
                    == before.view()[key].slots[u],
            some == (exists|j: int|
                0 <= j < MAX_ARENA_SLOTS && (#[trigger] entry.slots[j]).is_some()),
            after.view() == if some {
                before.view().insert(key, entry)
            } else {
                before.view().remove(key)
            },
        ensures
            after.covers(after_frames, publishing),
            forall|k: ScopedKey, u: int|
                0 <= u < MAX_ARENA_SLOTS ==> #[trigger] after.slot(k, u) == (if before.slot(k, u)
                    == Some(f) {
                    None
                } else {
                    before.slot(k, u)
                }),
    {
        assert forall|k: ScopedKey, u: int| 0 <= u < MAX_ARENA_SLOTS implies #[trigger] after.slot(
            k,
            u,
        ) == (if before.slot(k, u) == Some(f) {
            None
        } else {
            before.slot(k, u)
        }) by {
            if before.slot(k, u) == Some(f) {
                assert(before_frames.frame(f).bound_key == Some(k.key));
                let ft = before_frames.frame(f).tier.index() as int;
                assert(before.tier_slot_spec(ft) == (k.arena, u as u8));
                assert(k == key && u == local_slot);
            }
            if k == key && u != local_slot {
                assert(entry.slots[u] == before.slot(k, u));
                if entry.slots[u].is_some() {
                    assert(some);
                }
            }
        }
        assert forall|k: ScopedKey, u: int| 0 <= u < MAX_ARENA_SLOTS implies (#[trigger] after.slot(
            k,
            u,
        ) matches Some(g) ==> {
            &&& Some(g) != publishing
            &&& g.0 < after_frames.metas.len()
            &&& after_frames.meta(g).state == STATE_PUBLISHED
            &&& after_frames.frame(g).tier.valid(after.num_tiers())
            &&& after.tier_slot_spec(after_frames.frame(g).tier.index() as int) == (
                k.arena,
                u as u8,
            )
            &&& after_frames.frame(g).bound_key == Some(k.key)
            &&& after_frames.frame(g).bound_version == Some(after.view()[k].version_spec())
        }) by {
            if let Some(g) = after.slot(k, u) {
                assert(before.slot(k, u) == Some(g));
                assert(g != f);
                assert(after_frames.meta(g) == before_frames.meta(g));
                assert(after.view()[k].version_spec() == before.view()[k].version_spec());
            }
        }
        assert forall|g: FrameId|
            Some(g) != publishing && g.0 < after_frames.metas.len() && (
            #[trigger] after_frames.meta(g)).state == STATE_PUBLISHED implies {
            let info = after_frames.frame(g);
            &&& info.bound_key.is_some()
            &&& info.tier.valid(after.num_tiers())
            &&& {
                let (arena, ls) = after.tier_slot_spec(info.tier.index() as int);
                after.slot(ScopedKey::new(arena, info.bound_key.unwrap()), ls as int) == Some(g)
            }
        } by {
            assert(g != f);
            assert(before_frames.meta(g).state == STATE_PUBLISHED);
            let info = before_frames.frame(g);
            let (arena, ls) = before.tier_slot_spec(info.tier.index() as int);
            assert(before.slot(ScopedKey::new(arena, info.bound_key.unwrap()), ls as int) == Some(
                g,
            ));
        }
        assert forall|k| after.view().contains_key(k) implies exists|u: int|
            0 <= u < MAX_ARENA_SLOTS && #[trigger] after.slot(k, u).is_some() by {
            if k != key {
                let u = choose|u: int|
                    0 <= u < MAX_ARENA_SLOTS && #[trigger] before.slot(k, u).is_some();
                assert(after.slot(k, u) == before.slot(k, u));
            } else {
                let u = choose|u: int|
                    0 <= u < MAX_ARENA_SLOTS && (#[trigger] entry.slots[u]).is_some();
                assert(after.slot(k, u).is_some());
            }
        }
    }

    fn unlink(
        &mut self,
        frames: &mut FrameTable,
        f: FrameId,
        Ghost(publishing): Ghost<Option<FrameId>>,
        Ghost(v): Ghost<KernelView>,
    )
        requires
            old(self).covers(old(frames), publishing),
            old(frames).consistent(v),
            f.0 < old(frames).metas.len(),
            old(frames).meta(f).state == STATE_PUBLISHED,
            Some(f) != publishing,
        ensures
            final(frames).num_tiers == old(frames).num_tiers,
            final(frames).versions == old(frames).versions,
            final(frames).frame_size == old(frames).frame_size,
            final(frames).tier_frame_sizes == old(frames).tier_frame_sizes,
            final(frames).overflow_seqs == old(frames).overflow_seqs,
            final(self).tier_slots_spec() == old(self).tier_slots_spec(),
            forall|key: ScopedKey|
                key != ScopedKey::new(
                    old(self).tier_arena_spec(old(frames).frame(f).tier),
                    old(frames).frame(f).bound_key.unwrap(),
                ) ==> #[trigger] final(self).view().contains_key(key) == old(
                    self,
                ).view().contains_key(key) && (old(self).view().contains_key(key)
                    ==> final(self).view()[key] == old(self).view()[key]),
            final(self).covers(final(frames), publishing),
            final(frames).consistent(v),
            final(frames).bindings == old(frames).bindings,
            final(frames).metas.len() == old(frames).metas.len(),
            final(frames).ghosts == old(frames).ghosts,
            final(frames).meta(f).state == STATE_DRAINING,
            final(frames).meta(f).active_fenced_leases == old(frames).meta(f).active_fenced_leases,
            forall|g: FrameId|
                g != f && g.0 < old(frames).metas.len() ==> #[trigger] final(frames).meta(g) == old(
                    frames,
                ).meta(g),
            forall|k: ScopedKey, s: int|
                0 <= s < MAX_ARENA_SLOTS ==> #[trigger] final(self).slot(k, s) == (if old(
                    self,
                ).slot(k, s) == Some(f) {
                    None
                } else {
                    old(self).slot(k, s)
                }),
            forall|k: ScopedKey, s: int|
                0 <= s < MAX_ARENA_SLOTS ==> #[trigger] final(self).slot(k, s) == (if k
                    == ScopedKey::new(
                    old(self).tier_arena_spec(old(frames).frame(f).tier),
                    old(frames).frame(f).bound_key.unwrap(),
                ) && s == old(self).tier_local_slot_spec(old(frames).frame(f).tier) {
                    None
                } else {
                    old(self).slot(k, s)
                }),
            forall|k| #[trigger]
                final(self).view().contains_key(k) ==> old(self).view().contains_key(k)
                    && final(self).view()[k].version_packed == old(self).view()[k].version_packed,
    {
        let (obj_key, tier) = frames.bindings[f.0 as usize];
        assert(frames.meta(f).state == STATE_PUBLISHED);
        let (arena, local_slot) = self.tier_slot(tier);
        let key = ScopedKey::new(arena, obj_key);
        let s = local_slot as usize;
        assert(self.slot(key, s as int) == Some(f));
        let mut entry = *self.lookup(key).unwrap();
        entry.slots[s] = None;
        let mut some = false;
        for i in 0..MAX_ARENA_SLOTS
            invariant
                some == (exists|j: int| 0 <= j < i && (#[trigger] entry.slots[j]).is_some()),
        {
            if entry.slots[i].is_some() {
                some = true;
            }
        }
        self.set_entry(
            key,
            if some {
                Some(entry)
            } else {
                None
            },
        );
        let _ = frames.evict_frame(f, tier, Ghost(v));
        proof {
            Self::lemma_unlink_covers(
                old(self),
                self,
                old(frames),
                frames,
                f,
                key,
                s as int,
                entry,
                some,
                publishing,
            );
            assert forall|k: ScopedKey, u: int|
                0 <= u < MAX_ARENA_SLOTS implies #[trigger] self.slot(k, u) == (if k == key && u
                == s {
                None
            } else {
                old(self).slot(k, u)
            }) by {
                if k == key && u == s {
                    assert(old(self).slot(k, u) == Some(f));
                } else if old(self).slot(k, u) == Some(f) {
                    assert(old(frames).frame(f).bound_key == Some(k.key));
                    let ft = old(frames).frame(f).tier.index() as int;
                    assert(old(self).tier_slot_spec(ft) == (k.arena, u as u8));
                    assert(k == key && u == s);
                }
            }
        }
    }

    pub fn evict_frame(
        &mut self,
        frames: &mut FrameTable,
        f: FrameId,
        Ghost(v): Ghost<KernelView>,
    ) -> (result: Result<(), CoreError>)
        requires
            old(self).well_formed(old(frames)),
            old(frames).consistent(v),
        ensures
            final(self).tier_slots_spec() == old(self).tier_slots_spec(),
            forall|k| #[trigger]
                final(self).view().contains_key(k) ==> old(self).view().contains_key(k)
                    && final(self).view()[k].version_packed == old(self).view()[k].version_packed,
            final(frames).num_tiers_spec() == old(frames).num_tiers_spec(),
            final(frames).versions_spec() == old(frames).versions_spec(),
            final(frames).frame_size_spec() == old(frames).frame_size_spec(),
            final(frames).tier_frame_sizes_spec() == old(frames).tier_frame_sizes_spec(),
            final(frames).overflow_seqs_spec() == old(frames).overflow_seqs_spec(),
            final(frames).metas_spec().len() == old(frames).metas_spec().len(),
            final(frames).ghosts_spec() == old(frames).ghosts_spec(),
            result.is_ok() ==> final(frames).meta(f).active_fenced_leases == old(frames).meta(
                f,
            ).active_fenced_leases,
            forall|g: FrameId|
                g != f && g.0 < old(frames).metas_spec().len() ==> #[trigger] final(frames).meta(g)
                    == old(frames).meta(g),
            final(self).well_formed(final(frames)),
            final(frames).consistent(v),
            result.is_ok() == (f.0 < old(frames).metas_spec().len() && old(frames).meta(f).state
                == STATE_PUBLISHED),
            result.is_ok() ==> final(frames).meta(f).state == STATE_DRAINING,
            result.is_err() ==> result == Err(CoreError::StaleReplica) && *final(self) == *old(self)
                && *final(frames) == *old(frames),
            forall|k: ScopedKey, s: int|
                0 <= s < MAX_ARENA_SLOTS ==> #[trigger] final(self).slot(k, s) == (if old(
                    self,
                ).slot(k, s) == Some(f) {
                    None
                } else {
                    old(self).slot(k, s)
                }),
    {
        if f.0 as usize >= frames.metas.len() || frames.metas[f.0 as usize].state
            != STATE_PUBLISHED {
            return Err(CoreError::StaleReplica);
        }
        self.unlink(frames, f, Ghost(None), Ghost(v));
        Ok(())
    }

    #[cfg_attr(verus_only, verifier::loop_isolation(true))]
    fn clear_prior_slots(
        &mut self,
        frames: &mut FrameTable,
        Ghost(f): Ghost<FrameId>,
        Ghost(key): Ghost<ScopedKey>,
        s: usize,
        previous: CatalogEntry,
        replace: bool,
        entry: &mut CatalogEntry,
        Ghost(v): Ghost<KernelView>,
    )
        requires
            old(self).covers(old(frames), Some(f)),
            old(frames).consistent(v),
            f.0 < old(frames).metas.len(),
            old(frames).meta(f).state == STATE_PUBLISHED,
            s < MAX_ARENA_SLOTS,
            old(self).view().contains_key(key),
            old(self).view()[key] == previous,
            forall|u: int| 0 <= u < MAX_ARENA_SLOTS ==> (#[trigger] old(entry).slots[u]).is_none(),
        ensures
            final(frames).num_tiers == old(frames).num_tiers && final(frames).frame_size == old(
                frames,
            ).frame_size && final(frames).tier_frame_sizes == old(frames).tier_frame_sizes
                && final(frames).overflow_seqs == old(frames).overflow_seqs
                && final(frames).versions == old(frames).versions && final(frames).ghosts == old(
                frames,
            ).ghosts && final(frames).metas.len() == old(frames).metas.len(),
            final(frames).meta(f) == old(frames).meta(f) && final(frames).consistent(v),
            final(self).covers(final(frames), Some(f)) && final(entry).version_packed == old(
                entry,
            ).version_packed,
            final(self).tier_slots_spec() == old(self).tier_slots_spec(),
            forall|other: ScopedKey|
                other != key ==> #[trigger] final(self).view().contains_key(other) == old(
                    self,
                ).view().contains_key(other) && (old(self).view().contains_key(other)
                    ==> final(self).view()[other] == old(self).view()[other]),
            forall|g: FrameId|
                g.0 < old(frames).metas.len() && ((#[trigger] final(frames).meta(g)).state
                    == STATE_PUBLISHED || old(frames).in_flight_frame(g)) ==> final(frames).meta(g)
                    == old(frames).meta(g),
            forall|g: FrameId|
                g.0 < old(frames).metas.len() ==> (#[trigger] final(frames).meta(
                    g,
                )).active_fenced_leases == old(frames).meta(g).active_fenced_leases,
            forall|k: ScopedKey, u: int|
                0 <= u < MAX_ARENA_SLOTS && k != key ==> #[trigger] final(self).slot(k, u) == old(
                    self,
                ).slot(k, u),
            forall|u: int|
                0 <= u < MAX_ARENA_SLOTS ==> #[trigger] final(self).slot(key, u) == (if replace || u
                    == s {
                    None
                } else {
                    previous.slots[u]
                }),
            final(self).view().contains_key(key) ==> final(self).view()[key].version_packed
                == previous.version_packed,
            forall|u: int|
                0 <= u < MAX_ARENA_SLOTS ==> (#[trigger] final(entry).slots[u]) == (if !replace && u
                    != s {
                    previous.slots[u]
                } else {
                    None
                }),
    {
        hide(FrameTable::consistent);
        let ghost (committed, orig_self, orig_ver) = (*frames, *self, entry.version_packed);
        for i in 0..MAX_ARENA_SLOTS
            invariant
                self.num_tiers() == orig_self.num_tiers() && self.tier_slots@
                    == orig_self.tier_slots@ && s < MAX_ARENA_SLOTS && self.covers(frames, Some(f))
                    && frames.consistent(v) && f.0 < committed.metas.len() && committed.meta(
                    f,
                ).state == STATE_PUBLISHED,
                frames.num_tiers == committed.num_tiers && frames.frame_size == committed.frame_size
                    && frames.tier_frame_sizes == committed.tier_frame_sizes && frames.overflow_seqs
                    == committed.overflow_seqs && frames.versions == committed.versions
                    && frames.ghosts == committed.ghosts && frames.metas.len()
                    == committed.metas.len(),
                frames.meta(f) == committed.meta(f) && entry.version_packed == orig_ver,
                forall|other: ScopedKey|
                    other != key ==> #[trigger] self.view().contains_key(other)
                        == orig_self.view().contains_key(other) && (orig_self.view().contains_key(
                        other,
                    ) ==> self.view()[other] == orig_self.view()[other]),
                forall|g: FrameId|
                    g.0 < committed.metas.len() && ((#[trigger] frames.meta(g)).state
                        == STATE_PUBLISHED || committed.in_flight_frame(g)) ==> frames.meta(g)
                        == committed.meta(g),
                forall|g: FrameId|
                    g.0 < committed.metas.len() ==> (#[trigger] frames.meta(g)).active_fenced_leases
                        == committed.meta(g).active_fenced_leases,
                forall|k: ScopedKey, u: int|
                    0 <= u < MAX_ARENA_SLOTS && k != key ==> #[trigger] self.slot(k, u)
                        == orig_self.slot(k, u),
                forall|u: int|
                    0 <= u < MAX_ARENA_SLOTS ==> #[trigger] self.slot(key, u) == (if u < i && (
                    replace || u == s) {
                        None
                    } else {
                        previous.slots[u]
                    }),
                self.view().contains_key(key) ==> self.view()[key].version_packed
                    == previous.version_packed,
                forall|u: int|
                    0 <= u < MAX_ARENA_SLOTS ==> (#[trigger] entry.slots[u]) == (if u < i
                        && !replace && u != s {
                        previous.slots[u]
                    } else {
                        None
                    }),
        {
            if replace || i == s {
                if let Some(prior) = previous.slots[i] {
                    let ghost before_unlink = *self;
                    proof {
                        assert(self.slot(key, i as int) == Some(prior));
                        assert(frames.frame(prior).bound_key == Some(key.key));
                        let pt = frames.frame(prior).tier.index() as int;
                        assert(self.tier_slot_spec(pt) == (key.arena, i as u8));
                    }
                    self.unlink(frames, prior, Ghost(Some(f)), Ghost(v));
                    proof {
                        assert(ScopedKey::new(
                            before_unlink.tier_arena_spec(frames.frame(prior).tier),
                            frames.frame(prior).bound_key.unwrap(),
                        ) == key);
                        assert forall|other: ScopedKey|
                            other != key implies #[trigger] self.view().contains_key(other)
                            == orig_self.view().contains_key(other) && (
                        orig_self.view().contains_key(other) ==> self.view()[other]
                            == orig_self.view()[other]) by {
                            assert(before_unlink.view().contains_key(other)
                                == orig_self.view().contains_key(other));
                        }
                    }
                }
            } else {
                entry.slots[i] = previous.slots[i];
            }
        }
    }

    fn link_published_frame(
        &mut self,
        frames: &mut FrameTable,
        f: FrameId,
        key: ObjectKey,
        tier: TierId,
        version: VersionId,
        Ghost(v): Ghost<KernelView>,
    )
        requires
            old(self).covers(old(frames), Some(f)),
            old(frames).consistent(v),
            f.0 < old(frames).metas.len(),
            old(frames).meta(f).state == STATE_PUBLISHED,
            old(frames).frame(f).tier == tier,
            tier.valid(old(self).num_tiers()),
            old(frames).frame(f).bound_key == Some(key),
            old(frames).frame(f).bound_version == Some(version),
            version.well_formed(),
        ensures
            final(frames).num_tiers == old(frames).num_tiers,
            final(frames).frame_size == old(frames).frame_size && final(frames).tier_frame_sizes
                == old(frames).tier_frame_sizes && final(frames).metas.len() == old(
                frames,
            ).metas.len(),
            final(frames).versions == old(frames).versions,
            final(frames).ghosts == old(frames).ghosts,
            final(frames).meta(f) == old(frames).meta(f),
            final(frames).preserves_in_flight(old(frames), Some(f)),
            final(self).tier_slots_spec() == old(self).tier_slots_spec(),
            forall|g: FrameId|
                g != f && g.0 < old(frames).metas.len() ==> (#[trigger] final(frames).frame(g))
                    == old(frames).frame(g) && final(frames).meta(g).active_fenced_leases == old(
                    frames,
                ).meta(g).active_fenced_leases && (final(frames).published(g).is_some()
                    ==> final(frames).published(g) == old(frames).published(g)),
            forall|other: ScopedKey|
                other != ScopedKey::new(old(self).tier_arena_spec(tier), key)
                    ==> #[trigger] final(self).view().contains_key(other) == old(
                    self,
                ).view().contains_key(other) && (old(self).view().contains_key(other)
                    ==> final(self).view()[other] == old(self).view()[other]),
            final(self).well_formed(final(frames)),
            final(frames).consistent(v),
            final(self).slot(
                ScopedKey::new(old(self).tier_arena_spec(tier), key),
                old(self).tier_local_slot_spec(tier) as int,
            ) == Some(f),
            final(self).view().contains_key(ScopedKey::new(old(self).tier_arena_spec(tier), key)),
            final(self).view()[ScopedKey::new(old(self).tier_arena_spec(tier), key)].version_spec()
                == version,
            forall|u: int|
                #![trigger final(self).slot(ScopedKey::new(old(self).tier_arena_spec(tier), key), u)]
                0 <= u < MAX_ARENA_SLOTS && u != old(self).tier_local_slot_spec(tier) ==> {
                    let scoped = ScopedKey::new(old(self).tier_arena_spec(tier), key);
                    final(self).slot(scoped, u) == if old(self).view().contains_key(scoped) && old(
                        self,
                    ).view()[scoped].version_spec() == version {
                        old(self).slot(scoped, u)
                    } else {
                        None
                    }
                },
            forall|k: ScopedKey, s: int|
                0 <= s < MAX_ARENA_SLOTS && k != ScopedKey::new(
                    old(self).tier_arena_spec(tier),
                    key,
                ) ==> #[trigger] final(self).slot(k, s) == old(self).slot(k, s),
    {
        let (arena, local_slot) = self.tier_slot(tier);
        let scoped = ScopedKey::new(arena, key);
        let s = local_slot as usize;
        let mut entry = CatalogEntry::with_version(version, [None;MAX_ARENA_SLOTS]);
        if let Some(previous) = self.lookup(scoped) {
            let previous = *previous;
            let prev_ver = previous.version();
            let replace = prev_ver.origin_node != version.origin_node || prev_ver.seq
                != version.seq;
            self.clear_prior_slots(
                frames,
                Ghost(f),
                Ghost(scoped),
                s,
                previous,
                replace,
                &mut entry,
                Ghost(v),
            );
        }
        assert forall|u: int| 0 <= u < MAX_ARENA_SLOTS implies #[trigger] entry.slots[u]
            == self.slot(scoped, u) by {}
        assert(self.slot(scoped, s as int).is_none());
        assert(self.view().contains_key(scoped) ==> self.view()[scoped].version_spec() == version)
            by {
            if self.view().contains_key(scoped) {
                let u = choose|u: int|
                    0 <= u < MAX_ARENA_SLOTS && #[trigger] self.slot(scoped, u).is_some();
                assert(self.slot(scoped, u).is_some());
            }
        }
        proof {
            crate::spec::lemma_version_pack_unpack(version, entry.version_packed);
            if self.view().contains_key(scoped) {
                crate::spec::lemma_version_pack_unpack(version, self.view()[scoped].version_packed);
            }
        }
        let ghost mid_self = *self;
        self.attach(Ghost(frames), scoped, tier, local_slot, f, entry);
        assert forall|other: ScopedKey| other != scoped implies #[trigger] self.view().contains_key(
            other,
        ) == old(self).view().contains_key(other) && (old(self).view().contains_key(other)
            ==> self.view()[other] == old(self).view()[other]) by {
            assert(mid_self.view().contains_key(other) == old(self).view().contains_key(other));
        }
    }

    /// Link a newly published frame `f` only if no conflicting entry or slot replica
    /// already exists for `(arena, key)`. Never clears colder tiers' replicas.
    /// If deduplicated (`Err(existing)`), moves `f` to `STATE_DRAINING` and leaves `self` intact.
    pub(crate) fn link_if_absent(
        &mut self,
        frames: &mut FrameTable,
        f: FrameId,
        key: ObjectKey,
        tier: TierId,
        version: VersionId,
        Ghost(v): Ghost<KernelView>,
    ) -> (r: Result<(), FrameId>)
        requires
            old(self).covers(old(frames), Some(f)),
            old(frames).consistent(v),
            f.0 < old(frames).metas.len(),
            old(frames).meta(f).state == STATE_PUBLISHED,
            old(frames).frame(f).tier == tier,
            tier.valid(old(self).num_tiers()),
            old(frames).frame(f).bound_key == Some(key),
            old(frames).frame(f).bound_version == Some(version),
            version.well_formed(),
        ensures
            final(frames).num_tiers == old(frames).num_tiers,
            final(frames).frame_size == old(frames).frame_size && final(frames).tier_frame_sizes
                == old(frames).tier_frame_sizes && final(frames).metas.len() == old(
                frames,
            ).metas.len(),
            final(frames).versions == old(frames).versions,
            final(frames).ghosts == old(frames).ghosts,
            final(frames).preserves_in_flight(old(frames), Some(f)),
            final(self).well_formed(final(frames)),
            final(frames).consistent(v),
            final(self).tier_slots_spec() == old(self).tier_slots_spec(),
            forall|g: FrameId|
                g != f && g.0 < old(frames).metas.len() ==> (#[trigger] final(frames).frame(g))
                    == old(frames).frame(g) && final(frames).meta(g) == old(frames).meta(g),
            r.is_ok() ==> {
                let scoped = ScopedKey::new(old(self).tier_arena_spec(tier), key);
                &&& final(frames).meta(f) == old(frames).meta(f)
                &&& final(self).slot(scoped, old(self).tier_local_slot_spec(tier) as int) == Some(f)
                &&& final(self).view().contains_key(scoped)
                &&& final(self).view()[scoped].version_spec() == version
                &&& forall|other: ScopedKey|
                    other != scoped ==> #[trigger] final(self).view().contains_key(other) == old(
                        self,
                    ).view().contains_key(other) && (old(self).view().contains_key(other)
                        ==> final(self).view()[other] == old(self).view()[other])
                &&& forall|u: int|
                    0 <= u < MAX_ARENA_SLOTS && u != old(self).tier_local_slot_spec(tier)
                        ==> #[trigger] final(self).slot(scoped, u) == old(self).slot(scoped, u)
                &&& forall|k: ScopedKey, s: int|
                    0 <= s < MAX_ARENA_SLOTS && k != scoped ==> #[trigger] final(self).slot(k, s)
                        == old(self).slot(k, s)
            },
            r matches Err(existing) ==> {
                let scoped = ScopedKey::new(old(self).tier_arena_spec(tier), key);
                &&& *final(self) == *old(self)
                &&& final(frames).meta(f).state == STATE_DRAINING
                &&& final(frames).meta(f).active_fenced_leases == old(frames).meta(
                    f,
                ).active_fenced_leases
                &&& final(frames).frame(f).fenced_shares == old(frames).frame(f).fenced_shares
                &&& old(self).view().contains_key(scoped)
                &&& (old(self).slot(
                    scoped,
                    old(self).tier_local_slot_spec(tier) as int,
                ) matches Some(ex) ==> existing == ex)
                &&& exists|s: int|
                    0 <= s < MAX_ARENA_SLOTS && #[trigger] old(self).slot(scoped, s) == Some(
                        existing,
                    )
            },
    {
        let (arena, local_slot) = self.tier_slot(tier);
        let scoped = ScopedKey::new(arena, key);
        let s = local_slot as usize;
        if let Some(prev_ref) = self.lookup(scoped) {
            let prev = *prev_ref;
            let prev_ver = prev.version();
            let same_ver = prev_ver.origin_node == version.origin_node && prev_ver.seq
                == version.seq;
            if same_ver && prev.slots[s].is_none() {
                let mut entry = prev;
                assert(entry.version_spec() == prev_ver);
                assert(entry.version_spec() == version);
                self.attach(Ghost(frames), scoped, tier, local_slot, f, entry);
                return Ok(());
            }
            let existing = if let Some(ex) = prev.slots[s] {
                ex
            } else {
                let mut found: Option<FrameId> = None;
                for idx in 0..MAX_ARENA_SLOTS
                    invariant
                        found matches Some(ex) ==> exists|u: int|
                            0 <= u < MAX_ARENA_SLOTS && #[trigger] prev.slots[u] == Some(ex),
                        found.is_none() ==> forall|u: int|
                            0 <= u < idx ==> (#[trigger] prev.slots[u]).is_none(),
                {
                    if let Some(ex) = prev.slots[idx] {
                        if found.is_none() {
                            found = Some(ex);
                        }
                    }
                }
                proof {
                    let u = choose|u: int|
                        0 <= u < MAX_ARENA_SLOTS && #[trigger] self.slot(scoped, u).is_some();
                    assert(prev.slots[u] == self.slot(scoped, u));
                    assert(prev.slots[u].is_some());
                }
                found.unwrap()
            };
            proof {
                if let Some(ex) = prev.slots[s as int] {
                    assert(old(self).slot(scoped, s as int) == Some(existing));
                } else {
                    let u = choose|u: int|
                        0 <= u < MAX_ARENA_SLOTS && #[trigger] prev.slots[u] == Some(existing);
                    assert(old(self).slot(scoped, u) == Some(existing));
                }
            }
            let _ = frames.evict_frame(f, tier, Ghost(v));
            proof {
                assert forall|k: ScopedKey, u: int| 0 <= u < MAX_ARENA_SLOTS implies (
                #[trigger] self.slot(k, u) matches Some(g) ==> {
                    &&& Some(g) != Option::<FrameId>::None
                    &&& g.0 < frames.metas.len()
                    &&& frames.meta(g).state == STATE_PUBLISHED
                    &&& frames.frame(g).tier.valid(self.num_tiers())
                    &&& self.tier_slot_spec(frames.frame(g).tier.index() as int) == (
                        k.arena,
                        u as u8,
                    )
                    &&& frames.frame(g).bound_key == Some(k.key)
                    &&& frames.frame(g).bound_version == Some(self.view()[k].version_spec())
                }) by {
                    if let Some(g) = self.slot(k, u) {
                        assert(g != f);
                        assert(Some(g) != Some(f));
                        assert(frames.meta(g) == old(frames).meta(g));
                        assert(frames.frame(g) == old(frames).frame(g));
                    }
                }
                assert forall|g: FrameId|
                    Some(g) != Option::<FrameId>::None && g.0 < frames.metas.len() && (
                    #[trigger] frames.meta(g)).state == STATE_PUBLISHED implies {
                    let info = frames.frame(g);
                    &&& info.bound_key.is_some()
                    &&& info.tier.valid(self.num_tiers())
                    &&& {
                        let (a2, ls2) = self.tier_slot_spec(info.tier.index() as int);
                        self.slot(ScopedKey::new(a2, info.bound_key.unwrap()), ls2 as int) == Some(
                            g,
                        )
                    }
                } by {
                    assert(g != f);
                    assert(Some(g) != Some(f));
                    assert(old(frames).meta(g).state == STATE_PUBLISHED);
                    assert(frames.frame(g) == old(frames).frame(g));
                }
                assert forall|k: ScopedKey| self.view().contains_key(k) implies exists|u: int|
                    0 <= u < MAX_ARENA_SLOTS && #[trigger] self.slot(k, u).is_some() by {
                    assert(old(self).view().contains_key(k));
                }
                assert(self.well_formed(frames));
            }
            Err(existing)
        } else {
            let entry = CatalogEntry::with_version(version, [None;MAX_ARENA_SLOTS]);
            self.attach(Ghost(frames), scoped, tier, local_slot, f, entry);
            Ok(())
        }
    }

    pub(crate) fn publish_frame(
        &mut self,
        frames: &mut FrameTable,
        f: FrameId,
        ticket: Ticket,
        Ghost(cert): Ghost<ValueCertificate>,
        Ghost(v): Ghost<KernelView>,
    )
        requires
            old(self).well_formed(old(frames)),
            old(frames).except_frame(f, v),
            old(frames).meta(f).state == STATE_SEALING,
            !old(frames).meta(f).queued(),
            !old(frames).meta(f).reserved(),
            !old(frames).meta(f).token_checked_out(),
            old(frames).frame(f).binding(old(frames).meta(f), &v.timelines),
            old(frames).frame(f).authority(old(frames).meta(f), v.id()),
            old(frames).frame(f).covered(
                old(frames).meta(f),
                old(frames).ovf(f),
                &v.timelines,
                v.node,
                &v.ledger,
            ),
            old(frames).frame(f).completed_writes(cert),
            old(frames).frame(f).bound_key is Some,
            old(frames).frame(f).bound_version is Some,
            old(frames).versions_spec()@.contains_key(old(frames).frame(f).bound_version.unwrap())
                ==> old(frames).versions_spec()@[old(frames).frame(f).bound_version.unwrap()]
                == cert.bytes,
            cert.slot == old(frames).frame(f).slot,
            cert.bytes.len() == cert.slot.slot_len,
            v.timelines.issued(ticket.timeline_id(), ticket.sequence()),
            ticket != Ticket::NONE,
            cert.writer == v.timelines.events_spec()@[(ticket.timeline_id(), ticket.sequence())],
            event_succeeded(v.ledger, v.node, cert.writer),
            forall|h, run|
                reachable(h) && valid_run(h, run) && ledger_consistent_with_history(
                    v.ledger,
                    v.node,
                    h,
                    run,
                ) ==> #[trigger] certificate_valid_in(cert, h, run),
            old(frames).frame(f).tier.valid(old(frames).num_tiers),
            cert.slot.loc.node == v.node,
            cert.slot.slot_len == old(frames).tier_frame_size(old(frames).frame(f).tier),
            cert.slot.is_full(),
        ensures
            final(frames).num_tiers == old(frames).num_tiers,
            final(frames).frame_size == old(frames).frame_size && final(frames).tier_frame_sizes
                == old(frames).tier_frame_sizes && final(frames).metas.len() == old(
                frames,
            ).metas.len(),
            final(frames).versions_spec()@ == old(frames).versions_spec()@.insert(
                old(frames).frame(f).bound_version.unwrap(),
                cert.bytes,
            ),
            final(frames).frame(f) == (FrameGhost { cert: Some(cert), ..old(frames).frame(f) }),
            final(frames).preserves_in_flight(old(frames), Some(f)),
            final(self).tier_slots_spec() == old(self).tier_slots_spec(),
            forall|g: FrameId|
                g != f && g.0 < old(frames).metas.len() ==> (#[trigger] final(frames).frame(g))
                    == old(frames).frame(g) && final(frames).meta(g).active_fenced_leases == old(
                    frames,
                ).meta(g).active_fenced_leases && (final(frames).published(g).is_some()
                    ==> final(frames).published(g) == old(frames).published(g)),
            forall|other: ScopedKey|
                other != ScopedKey::new(
                    old(self).tier_arena_spec(old(frames).frame(f).tier),
                    old(frames).frame(f).bound_key.unwrap(),
                ) ==> #[trigger] final(self).view().contains_key(other) == old(
                    self,
                ).view().contains_key(other) && (old(self).view().contains_key(other)
                    ==> final(self).view()[other] == old(self).view()[other]),
            final(self).well_formed(final(frames)),
            final(frames).consistent(v),
            final(frames).meta(f).state == STATE_PUBLISHED,
            final(frames).frame(f).cert == Some(cert),
            final(self).slot(
                ScopedKey::new(
                    old(self).tier_arena_spec(old(frames).frame(f).tier),
                    old(frames).frame(f).bound_key.unwrap(),
                ),
                old(self).tier_local_slot_spec(old(frames).frame(f).tier) as int,
            ) == Some(f),
            final(self).view().contains_key(
                ScopedKey::new(
                    old(self).tier_arena_spec(old(frames).frame(f).tier),
                    old(frames).frame(f).bound_key.unwrap(),
                ),
            ),
            final(self).view()[ScopedKey::new(
                old(self).tier_arena_spec(old(frames).frame(f).tier),
                old(frames).frame(f).bound_key.unwrap(),
            )].version_spec() == old(frames).frame(f).bound_version.unwrap(),
            forall|u: int|
                #![trigger final(self).slot(ScopedKey::new(old(self).tier_arena_spec(old(frames).frame(f).tier), old(frames).frame(f).bound_key.unwrap()), u)]
                0 <= u < MAX_ARENA_SLOTS && u != old(self).tier_local_slot_spec(
                    old(frames).frame(f).tier,
                ) ==> {
                    let scoped = ScopedKey::new(
                        old(self).tier_arena_spec(old(frames).frame(f).tier),
                        old(frames).frame(f).bound_key.unwrap(),
                    );
                    final(self).slot(scoped, u) == if old(self).view().contains_key(scoped) && old(
                        self,
                    ).view()[scoped].version_spec() == old(frames).frame(f).bound_version.unwrap() {
                        old(self).slot(scoped, u)
                    } else {
                        None
                    }
                },
            forall|k: ScopedKey, s: int|
                0 <= s < MAX_ARENA_SLOTS && k != ScopedKey::new(
                    old(self).tier_arena_spec(old(frames).frame(f).tier),
                    old(frames).frame(f).bound_key.unwrap(),
                ) ==> #[trigger] final(self).slot(k, s) == old(self).slot(k, s),
    {
        let (key, tier) = frames.bindings[f.0 as usize];
        let version = VersionId::unpack(frames.metas[f.0 as usize].version_packed);
        proof {
            crate::spec::lemma_version_pack_unpack(
                frames.frame(f).bound_version.unwrap(),
                frames.meta(f).version_packed,
            );
        }
        frames.publish_frame(f, ticket, Ghost(cert), Ghost(v));
        proof {
            self.begin_publication(*old(frames), *frames, f);
        }
        self.link_published_frame(frames, f, key, tier, version, Ghost(v));
    }

    pub(crate) fn publish_frame_if_absent(
        &mut self,
        frames: &mut FrameTable,
        f: FrameId,
        ticket: Ticket,
        Ghost(cert): Ghost<ValueCertificate>,
        Ghost(v): Ghost<KernelView>,
    ) -> (r: Result<(), FrameId>)
        requires
            old(self).well_formed(old(frames)),
            old(frames).except_frame(f, v),
            old(frames).meta(f).state == STATE_SEALING,
            !old(frames).meta(f).queued(),
            !old(frames).meta(f).reserved(),
            !old(frames).meta(f).token_checked_out(),
            old(frames).frame(f).binding(old(frames).meta(f), &v.timelines),
            old(frames).frame(f).authority(old(frames).meta(f), v.id()),
            old(frames).frame(f).covered(
                old(frames).meta(f),
                old(frames).ovf(f),
                &v.timelines,
                v.node,
                &v.ledger,
            ),
            old(frames).frame(f).completed_writes(cert),
            old(frames).frame(f).bound_key is Some,
            old(frames).frame(f).bound_version is Some,
            old(frames).versions_spec()@.contains_key(old(frames).frame(f).bound_version.unwrap())
                ==> old(frames).versions_spec()@[old(frames).frame(f).bound_version.unwrap()]
                == cert.bytes,
            cert.slot == old(frames).frame(f).slot,
            cert.bytes.len() == cert.slot.slot_len,
            v.timelines.issued(ticket.timeline_id(), ticket.sequence()),
            ticket != Ticket::NONE,
            cert.writer == v.timelines.events_spec()@[(ticket.timeline_id(), ticket.sequence())],
            event_succeeded(v.ledger, v.node, cert.writer),
            forall|h, run|
                reachable(h) && valid_run(h, run) && ledger_consistent_with_history(
                    v.ledger,
                    v.node,
                    h,
                    run,
                ) ==> #[trigger] certificate_valid_in(cert, h, run),
            old(frames).frame(f).tier.valid(old(frames).num_tiers),
            cert.slot.loc.node == v.node,
            cert.slot.slot_len == old(frames).tier_frame_size(old(frames).frame(f).tier),
            cert.slot.is_full(),
        ensures
            final(frames).num_tiers == old(frames).num_tiers,
            final(frames).frame_size == old(frames).frame_size && final(frames).tier_frame_sizes
                == old(frames).tier_frame_sizes && final(frames).metas.len() == old(
                frames,
            ).metas.len(),
            final(frames).versions_spec()@ == old(frames).versions_spec()@.insert(
                old(frames).frame(f).bound_version.unwrap(),
                cert.bytes,
            ),
            final(frames).frame(f) == (FrameGhost { cert: Some(cert), ..old(frames).frame(f) }),
            final(frames).preserves_in_flight(old(frames), Some(f)),
            final(self).well_formed(final(frames)),
            final(frames).consistent(v),
            final(self).tier_slots_spec() == old(self).tier_slots_spec(),
            forall|g: FrameId|
                g != f && g.0 < old(frames).metas.len() ==> (#[trigger] final(frames).frame(g))
                    == old(frames).frame(g) && final(frames).meta(g) == old(frames).meta(g),
            r.is_ok() ==> {
                let scoped = ScopedKey::new(
                    old(self).tier_arena_spec(old(frames).frame(f).tier),
                    old(frames).frame(f).bound_key.unwrap(),
                );
                &&& final(frames).meta(f).state == STATE_PUBLISHED
                &&& final(frames).meta(f).active_fenced_leases == old(frames).meta(
                    f,
                ).active_fenced_leases
                &&& final(self).slot(
                    scoped,
                    old(self).tier_local_slot_spec(old(frames).frame(f).tier) as int,
                ) == Some(f)
                &&& final(self).view().contains_key(scoped)
                &&& final(self).view()[scoped].version_spec() == old(frames).frame(
                    f,
                ).bound_version.unwrap()
                &&& forall|other: ScopedKey|
                    other != scoped ==> #[trigger] final(self).view().contains_key(other) == old(
                        self,
                    ).view().contains_key(other) && (old(self).view().contains_key(other)
                        ==> final(self).view()[other] == old(self).view()[other])
            },
            r matches Err(existing) ==> {
                let scoped = ScopedKey::new(
                    old(self).tier_arena_spec(old(frames).frame(f).tier),
                    old(frames).frame(f).bound_key.unwrap(),
                );
                &&& *final(self) == *old(self)
                &&& final(frames).meta(f).state == STATE_DRAINING
                &&& final(frames).meta(f).active_fenced_leases == old(frames).meta(
                    f,
                ).active_fenced_leases
                &&& final(frames).frame(f).fenced_shares == old(frames).frame(f).fenced_shares
                &&& old(self).view().contains_key(scoped)
                &&& (old(self).slot(
                    scoped,
                    old(self).tier_local_slot_spec(old(frames).frame(f).tier) as int,
                ) matches Some(ex) ==> existing == ex)
                &&& exists|s: int|
                    0 <= s < MAX_ARENA_SLOTS && #[trigger] old(self).slot(scoped, s) == Some(
                        existing,
                    )
            },
    {
        let (key, tier) = frames.bindings[f.0 as usize];
        let version = VersionId::unpack(frames.metas[f.0 as usize].version_packed);
        proof {
            crate::spec::lemma_version_pack_unpack(
                frames.frame(f).bound_version.unwrap(),
                frames.meta(f).version_packed,
            );
        }
        frames.publish_frame(f, ticket, Ghost(cert), Ghost(v));
        proof {
            self.begin_publication(*old(frames), *frames, f);
        }
        self.link_if_absent(frames, f, key, tier, version, Ghost(v))
    }

    pub fn publish_frame_with_token(
        &mut self,
        frames: &mut FrameTable,
        f: FrameId,
        Tracked(tok): Tracked<SlotToken>,
        ticket: Ticket,
        Ghost(cert): Ghost<ValueCertificate>,
        Ghost(v): Ghost<KernelView>,
    )
        requires
            old(self).well_formed(old(frames)),
            old(frames).consistent(v),
            f.0 < old(frames).metas_spec().len(),
            old(frames).meta(f).state == STATE_SEALING,
            !old(frames).meta(f).queued(),
            !old(frames).meta(f).reserved(),
            old(frames).frame(f).token is None,
            old(frames).frame(f).bound_key is Some,
            old(frames).frame(f).bound_version is Some,
            old(frames).versions_spec()@.contains_key(old(frames).frame(f).bound_version.unwrap())
                ==> old(frames).versions_spec()@[old(frames).frame(f).bound_version.unwrap()]
                == cert.bytes,
            slot_is_owned(tok, v.id(), old(frames).frame(f).slot.loc),
            slot_frontier(tok).readers.subset_of(v.ledger.citations(v.node)),
            slot_frontier(tok).last_writer == Some(cert.writer),
            cert.slot == old(frames).frame(f).slot,
            cert.bytes.len() == cert.slot.slot_len,
            v.timelines.issued(ticket.timeline_id(), ticket.sequence()),
            ticket != Ticket::NONE,
            cert.writer == v.timelines.events_spec()@[(ticket.timeline_id(), ticket.sequence())],
            event_succeeded(v.ledger, v.node, cert.writer),
            forall|h, run|
                reachable(h) && valid_run(h, run) && ledger_consistent_with_history(
                    v.ledger,
                    v.node,
                    h,
                    run,
                ) ==> #[trigger] certificate_valid_in(cert, h, run),
        ensures
            final(frames).num_tiers_spec() == old(frames).num_tiers_spec(),
            final(frames).frame_size_spec() == old(frames).frame_size_spec()
                && final(frames).tier_frame_sizes_spec() == old(frames).tier_frame_sizes_spec()
                && final(frames).metas_spec().len() == old(frames).metas_spec().len(),
            final(frames).versions_spec()@ == old(frames).versions_spec()@.insert(
                old(frames).frame(f).bound_version.unwrap(),
                cert.bytes,
            ),
            final(frames).frame(f) == (FrameGhost {
                token: Some(tok),
                cert: Some(cert),
                ..old(frames).frame(f)
            }),
            final(frames).preserves_in_flight(old(frames), Some(f)),
            final(self).tier_slots_spec() == old(self).tier_slots_spec(),
            forall|g: FrameId|
                g != f && g.0 < old(frames).metas_spec().len() ==> (#[trigger] final(frames).frame(
                    g,
                )) == old(frames).frame(g) && final(frames).meta(g).active_fenced_leases == old(
                    frames,
                ).meta(g).active_fenced_leases && (final(frames).published(g).is_some()
                    ==> final(frames).published(g) == old(frames).published(g)),
            forall|other: ScopedKey|
                other != ScopedKey::new(
                    old(self).tier_arena_spec(old(frames).frame(f).tier),
                    old(frames).frame(f).bound_key.unwrap(),
                ) ==> #[trigger] final(self).view().contains_key(other) == old(
                    self,
                ).view().contains_key(other) && (old(self).view().contains_key(other)
                    ==> final(self).view()[other] == old(self).view()[other]),
            final(self).well_formed(final(frames)),
            final(frames).consistent(v),
            final(frames).meta(f).state == STATE_PUBLISHED,
            final(frames).frame(f).cert == Some(cert),
            final(self).slot(
                ScopedKey::new(
                    old(self).tier_arena_spec(old(frames).frame(f).tier),
                    old(frames).frame(f).bound_key.unwrap(),
                ),
                old(self).tier_local_slot_spec(old(frames).frame(f).tier) as int,
            ) == Some(f),
            final(self).view().contains_key(
                ScopedKey::new(
                    old(self).tier_arena_spec(old(frames).frame(f).tier),
                    old(frames).frame(f).bound_key.unwrap(),
                ),
            ),
            final(self).view()[ScopedKey::new(
                old(self).tier_arena_spec(old(frames).frame(f).tier),
                old(frames).frame(f).bound_key.unwrap(),
            )].version_spec() == old(frames).frame(f).bound_version.unwrap(),
            forall|u: int|
                #![trigger final(self).slot(ScopedKey::new(old(self).tier_arena_spec(old(frames).frame(f).tier), old(frames).frame(f).bound_key.unwrap()), u)]
                0 <= u < MAX_ARENA_SLOTS && u != old(self).tier_local_slot_spec(
                    old(frames).frame(f).tier,
                ) ==> {
                    let scoped = ScopedKey::new(
                        old(self).tier_arena_spec(old(frames).frame(f).tier),
                        old(frames).frame(f).bound_key.unwrap(),
                    );
                    final(self).slot(scoped, u) == if old(self).view().contains_key(scoped) && old(
                        self,
                    ).view()[scoped].version_spec() == old(frames).frame(f).bound_version.unwrap() {
                        old(self).slot(scoped, u)
                    } else {
                        None
                    }
                },
            forall|k: ScopedKey, s: int|
                0 <= s < MAX_ARENA_SLOTS && k != ScopedKey::new(
                    old(self).tier_arena_spec(old(frames).frame(f).tier),
                    old(frames).frame(f).bound_key.unwrap(),
                ) ==> #[trigger] final(self).slot(k, s) == old(self).slot(k, s),
    {
        let (key, tier) = frames.bindings[f.0 as usize];
        let version = VersionId::unpack(frames.metas[f.0 as usize].version_packed);
        proof {
            assert(frames.valid_frame(f, v));
            crate::spec::lemma_version_pack_unpack(
                frames.frame(f).bound_version.unwrap(),
                frames.meta(f).version_packed,
            );
        }
        frames.publish_with_token(f, Tracked(tok), ticket, Ghost(cert), Ghost(v));
        proof {
            self.begin_publication(*old(frames), *frames, f);
        }
        self.link_published_frame(frames, f, key, tier, version, Ghost(v));
    }

    pub fn publish_frame_with_token_if_absent(
        &mut self,
        frames: &mut FrameTable,
        f: FrameId,
        Tracked(tok): Tracked<SlotToken>,
        ticket: Ticket,
        Ghost(cert): Ghost<ValueCertificate>,
        Ghost(v): Ghost<KernelView>,
    ) -> (r: Result<(), FrameId>)
        requires
            old(self).well_formed(old(frames)),
            old(frames).consistent(v),
            f.0 < old(frames).metas_spec().len(),
            old(frames).meta(f).state == STATE_SEALING,
            !old(frames).meta(f).queued(),
            !old(frames).meta(f).reserved(),
            old(frames).frame(f).token is None,
            old(frames).frame(f).bound_key is Some,
            old(frames).frame(f).bound_version is Some,
            old(frames).versions_spec()@.contains_key(old(frames).frame(f).bound_version.unwrap())
                ==> old(frames).versions_spec()@[old(frames).frame(f).bound_version.unwrap()]
                == cert.bytes,
            slot_is_owned(tok, v.id(), old(frames).frame(f).slot.loc),
            slot_frontier(tok).readers.subset_of(v.ledger.citations(v.node)),
            slot_frontier(tok).last_writer == Some(cert.writer),
            cert.slot == old(frames).frame(f).slot,
            cert.bytes.len() == cert.slot.slot_len,
            v.timelines.issued(ticket.timeline_id(), ticket.sequence()),
            ticket != Ticket::NONE,
            cert.writer == v.timelines.events_spec()@[(ticket.timeline_id(), ticket.sequence())],
            event_succeeded(v.ledger, v.node, cert.writer),
            forall|h, run|
                reachable(h) && valid_run(h, run) && ledger_consistent_with_history(
                    v.ledger,
                    v.node,
                    h,
                    run,
                ) ==> #[trigger] certificate_valid_in(cert, h, run),
        ensures
            final(frames).num_tiers_spec() == old(frames).num_tiers_spec(),
            final(frames).frame_size_spec() == old(frames).frame_size_spec()
                && final(frames).tier_frame_sizes_spec() == old(frames).tier_frame_sizes_spec()
                && final(frames).metas_spec().len() == old(frames).metas_spec().len(),
            final(frames).versions_spec()@ == old(frames).versions_spec()@.insert(
                old(frames).frame(f).bound_version.unwrap(),
                cert.bytes,
            ),
            final(frames).frame(f) == (FrameGhost {
                token: Some(tok),
                cert: Some(cert),
                ..old(frames).frame(f)
            }),
            final(frames).preserves_in_flight(old(frames), Some(f)),
            final(self).well_formed(final(frames)),
            final(frames).consistent(v),
            final(self).tier_slots_spec() == old(self).tier_slots_spec(),
            forall|g: FrameId|
                g != f && g.0 < old(frames).metas_spec().len() ==> (#[trigger] final(frames).frame(
                    g,
                )) == old(frames).frame(g) && final(frames).meta(g) == old(frames).meta(g),
            r.is_ok() ==> {
                let scoped = ScopedKey::new(
                    old(self).tier_arena_spec(old(frames).frame(f).tier),
                    old(frames).frame(f).bound_key.unwrap(),
                );
                &&& final(frames).meta(f).state == STATE_PUBLISHED
                &&& final(frames).meta(f).active_fenced_leases == old(frames).meta(
                    f,
                ).active_fenced_leases
                &&& final(self).slot(
                    scoped,
                    old(self).tier_local_slot_spec(old(frames).frame(f).tier) as int,
                ) == Some(f)
                &&& final(self).view().contains_key(scoped)
                &&& final(self).view()[scoped].version_spec() == old(frames).frame(
                    f,
                ).bound_version.unwrap()
                &&& forall|other: ScopedKey|
                    other != scoped ==> #[trigger] final(self).view().contains_key(other) == old(
                        self,
                    ).view().contains_key(other) && (old(self).view().contains_key(other)
                        ==> final(self).view()[other] == old(self).view()[other])
            },
            r matches Err(existing) ==> {
                let scoped = ScopedKey::new(
                    old(self).tier_arena_spec(old(frames).frame(f).tier),
                    old(frames).frame(f).bound_key.unwrap(),
                );
                &&& *final(self) == *old(self)
                &&& final(frames).meta(f).state == STATE_DRAINING
                &&& final(frames).meta(f).active_fenced_leases == old(frames).meta(
                    f,
                ).active_fenced_leases
                &&& final(frames).frame(f).fenced_shares == old(frames).frame(f).fenced_shares
                &&& old(self).view().contains_key(scoped)
                &&& (old(self).slot(
                    scoped,
                    old(self).tier_local_slot_spec(old(frames).frame(f).tier) as int,
                ) matches Some(ex) ==> existing == ex)
                &&& exists|s: int|
                    0 <= s < MAX_ARENA_SLOTS && #[trigger] old(self).slot(scoped, s) == Some(
                        existing,
                    )
            },
    {
        let (key, tier) = frames.bindings[f.0 as usize];
        let version = VersionId::unpack(frames.metas[f.0 as usize].version_packed);
        proof {
            assert(frames.valid_frame(f, v));
            crate::spec::lemma_version_pack_unpack(
                frames.frame(f).bound_version.unwrap(),
                frames.meta(f).version_packed,
            );
        }
        frames.publish_with_token(f, Tracked(tok), ticket, Ghost(cert), Ghost(v));
        proof {
            self.begin_publication(*old(frames), *frames, f);
        }
        self.link_if_absent(frames, f, key, tier, version, Ghost(v))
    }

    proof fn begin_publication(&self, before: FrameTable, after: FrameTable, f: FrameId)
        requires
            self.well_formed(&before),
            before.num_tiers == after.num_tiers,
            before.meta(f).state == STATE_SEALING,
            before.metas.len() == after.metas.len(),
            forall|g: FrameId|
                g != f && g.0 < before.metas.len() ==> #[trigger] after.meta(g) == before.meta(g)
                    && after.frame(g) == before.frame(g),
        ensures
            self.covers(&after, Some(f)),
    {
        assert forall|k: ScopedKey, u: int| 0 <= u < MAX_ARENA_SLOTS implies (#[trigger] self.slot(
            k,
            u,
        ) matches Some(g) ==> {
            &&& g != f
            &&& g.0 < after.metas.len()
            &&& after.meta(g).state == STATE_PUBLISHED
            &&& after.frame(g).tier.valid(self.num_tiers())
            &&& self.tier_slot_spec(after.frame(g).tier.index() as int) == (k.arena, u as u8)
            &&& after.frame(g).bound_key == Some(k.key)
            &&& after.frame(g).bound_version == Some(self.view()[k].version_spec())
        }) by {
            if let Some(g) = self.slot(k, u) {
                assert(before.meta(g).state == STATE_PUBLISHED);
                assert(after.meta(g) == before.meta(g));
            }
        }
        assert forall|g: FrameId|
            g != f && g.0 < after.metas.len() && (#[trigger] after.meta(g)).state
                == STATE_PUBLISHED implies {
            let info = after.frame(g);
            &&& info.bound_key.is_some()
            &&& info.tier.valid(self.num_tiers())
            &&& {
                let (arena, ls) = self.tier_slot_spec(info.tier.index() as int);
                self.slot(ScopedKey::new(arena, info.bound_key.unwrap()), ls as int) == Some(g)
            }
        } by {
            assert(before.meta(g).state == STATE_PUBLISHED);
        }
    }

    fn attach(
        &mut self,
        Ghost(frames): Ghost<&FrameTable>,
        key: ScopedKey,
        tier: TierId,
        local_slot: u8,
        f: FrameId,
        mut entry: CatalogEntry,
    )
        requires
            old(self).covers(frames, Some(f)),
            tier.valid(old(self).num_tiers()),
            old(self).tier_slot_spec(tier.index() as int) == (key.arena, local_slot),
            (local_slot as usize) < MAX_ARENA_SLOTS,
            f.0 < frames.metas.len(),
            frames.meta(f).state == STATE_PUBLISHED,
            frames.frame(f).tier == tier,
            frames.frame(f).bound_key == Some(key.key),
            frames.frame(f).bound_version == Some(entry.version_spec()),
            forall|u: int|
                0 <= u < MAX_ARENA_SLOTS ==> #[trigger] entry.slots[u] == old(self).slot(key, u),
            old(self).slot(key, local_slot as int).is_none(),
            old(self).view().contains_key(key) ==> old(self).view()[key].version_packed
                == entry.version_packed,
        ensures
            final(self).tier_slots_spec() == old(self).tier_slots_spec(),
            forall|other: ScopedKey|
                other != key ==> #[trigger] final(self).view().contains_key(other) == old(
                    self,
                ).view().contains_key(other) && (old(self).view().contains_key(other)
                    ==> final(self).view()[other] == old(self).view()[other]),
            final(self).well_formed(frames),
            final(self).slot(key, local_slot as int) == Some(f),
            final(self).view().contains_key(key),
            final(self).view()[key].version_packed == entry.version_packed,
            final(self).view()[key].version_spec() == entry.version_spec(),
            forall|u: int|
                0 <= u < MAX_ARENA_SLOTS && u != local_slot ==> #[trigger] final(self).slot(key, u)
                    == old(self).slot(key, u),
            forall|k: ScopedKey, u: int|
                0 <= u < MAX_ARENA_SLOTS && k != key ==> #[trigger] final(self).slot(k, u) == old(
                    self,
                ).slot(k, u),
    {
        let s = local_slot as usize;
        entry.slots[s] = Some(f);
        let ghost before_insert = *self;
        self.set_entry(key, Some(entry));
        assert forall|k: ScopedKey, u: int| 0 <= u < MAX_ARENA_SLOTS implies #[trigger] self.slot(
            k,
            u,
        ) == (if k == key && u == s {
            Some(f)
        } else {
            before_insert.slot(k, u)
        }) by {
            if k == key {
                assert(self.view().contains_key(key));
                assert(self.view()[key] == entry);
                if u == s {
                    assert(entry.slots[s as int] == Some(f));
                } else {
                    assert(entry.slots[u] == before_insert.slot(key, u));
                }
            }
        }
        assert forall|k: ScopedKey, u: int| 0 <= u < MAX_ARENA_SLOTS implies (#[trigger] self.slot(
            k,
            u,
        ) matches Some(g) ==> {
            &&& g.0 < frames.metas.len()
            &&& frames.meta(g).state == STATE_PUBLISHED
            &&& frames.frame(g).tier.valid(self.num_tiers())
            &&& self.tier_slot_spec(frames.frame(g).tier.index() as int) == (k.arena, u as u8)
            &&& frames.frame(g).bound_key == Some(k.key)
            &&& frames.frame(g).bound_version == Some(self.view()[k].version_spec())
        }) by {
            if let Some(g) = self.slot(k, u) {
                if k != key || u != s {
                    assert(before_insert.slot(k, u) == Some(g));
                    assert(before_insert.view().contains_key(k));
                    assert(self.view()[k].version_packed == before_insert.view()[k].version_packed);
                }
            }
        }
        assert forall|g: FrameId|
            g.0 < frames.metas.len() && (#[trigger] frames.meta(g)).state
                == STATE_PUBLISHED implies {
            let info = frames.frame(g);
            &&& info.bound_key.is_some()
            &&& info.tier.valid(self.num_tiers())
            &&& {
                let (a2, ls2) = self.tier_slot_spec(info.tier.index() as int);
                self.slot(ScopedKey::new(a2, info.bound_key.unwrap()), ls2 as int) == Some(g)
            }
        } by {
            if g != f {
                let info = frames.frame(g);
                let (a2, ls2) = self.tier_slot_spec(info.tier.index() as int);
                let bk = ScopedKey::new(a2, info.bound_key.unwrap());
                assert(before_insert.slot(bk, ls2 as int) == Some(g));
                assert(!(bk == key && ls2 == local_slot));
            }
        }
        assert forall|k| self.view().contains_key(k) implies exists|u: int|
            0 <= u < MAX_ARENA_SLOTS && #[trigger] self.slot(k, u).is_some() by {
            if k == key {
                assert(self.slot(k, s as int).is_some());
            } else {
                let u = choose|u: int|
                    0 <= u < MAX_ARENA_SLOTS && #[trigger] before_insert.slot(k, u).is_some();
                assert(self.slot(k, u).is_some());
            }
        }
    }
}

} // verus!
