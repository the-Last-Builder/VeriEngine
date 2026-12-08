use crate::{frame::*, spec::*};
mod lifecycle;
#[cfg(verus_only)]
use vstd::arithmetic::power2::{
    is_pow2_equiv, is_pow2_exists, lemma_pow2, lemma_pow2_strictly_increases, lemma_pow2_unfold,
    pow2,
};
use vstd::prelude::*;

verus! {

pub const DEFAULT_BUCKETS: usize = 4096;

pub const MAX_RECOMMENDED_BUCKETS: usize = 4_194_304;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CatalogEntry {
    pub version_packed: u64,
    pub slots: [Option<FrameId>; MAX_ARENA_SLOTS],
}

impl CatalogEntry {
    pub open spec fn version_spec(self) -> VersionId {
        VersionId::decoded(self.version_packed)
    }

    pub fn version(&self) -> (v: VersionId)
        ensures
            v == self.version_spec(),
            v.well_formed(),
    {
        VersionId::unpack(self.version_packed)
    }

    pub fn with_version(version: VersionId, slots: [Option<FrameId>; MAX_ARENA_SLOTS]) -> (e: Self)
        requires
            version.well_formed(),
        ensures
            e.version_spec() == version,
            e.slots == slots,
    {
        proof {
            lemma_version_pack_unpack(version, version.packed());
        }
        Self { version_packed: version.pack(), slots }
    }
}

pub struct Catalog {
    num_tiers: usize,
    tier_slots: Vec<(ArenaId, u8)>,
    num_buckets: usize,
    buckets: Vec<Vec<(ScopedKey, CatalogEntry)>>,
    _positions: Ghost<Map<ScopedKey, usize>>,
}

impl ScopedKey {
    fn same_key(&self, other: &Self) -> (b: bool)
        ensures
            b == (*self == *other),
    {
        let equal = self.arena.0 == other.arena.0 && self.key.0[0] == other.key.0[0]
            && self.key.0[1] == other.key.0[1] && self.key.0[2] == other.key.0[2] && self.key.0[3]
            == other.key.0[3];
        assert(equal ==> self.arena == other.arena && self.key.0 =~= other.key.0);
        equal
    }
}

impl Catalog {
    pub closed spec fn num_tiers(&self) -> usize {
        self.num_tiers
    }

    pub fn tier_count(&self) -> (n: usize)
        ensures
            n == self.num_tiers(),
    {
        self.num_tiers
    }

    pub closed spec fn num_buckets(&self) -> usize {
        self.num_buckets
    }

    pub fn bucket_count(&self) -> (n: usize)
        ensures
            n == self.num_buckets(),
    {
        self.num_buckets
    }

    pub closed spec fn tier_slots_spec(&self) -> Seq<(ArenaId, u8)> {
        self.tier_slots@
    }

    pub proof fn lemma_tier_slots_len(&self)
        requires
            self.indexed(),
        ensures
            self.tier_slots_spec().len() == self.num_tiers(),
    {
    }

    pub open spec fn tier_slot_spec(&self, t: int) -> (ArenaId, u8) {
        self.tier_slots_spec()[t]
    }

    pub open spec fn tier_arena_spec(&self, tier: TierId) -> ArenaId {
        self.tier_slot_spec(tier.index() as int).0
    }

    pub open spec fn tier_local_slot_spec(&self, tier: TierId) -> u8 {
        self.tier_slot_spec(tier.index() as int).1
    }

    pub fn tier_slot(&self, tier: TierId) -> (r: (ArenaId, u8))
        requires
            self.indexed(),
            tier.valid(self.num_tiers()),
        ensures
            r == self.tier_slot_spec(tier.index() as int),
            (r.1 as usize) < MAX_ARENA_SLOTS,
    {
        self.tier_slots[tier.as_index()]
    }

    pub open spec fn bucket_index_spec(key: ScopedKey, num_buckets: usize) -> usize {
        ((((key.key.0[0] ^ key.key.0[1] ^ (key.arena.0 as u64)) as usize) % num_buckets) as usize)
    }

    fn bucket_idx(&self, key: &ScopedKey) -> (idx: usize)
        requires
            self.num_buckets > 0,
            self.buckets@.len() == self.num_buckets,
        ensures
            idx == Self::bucket_index_spec(*key, self.num_buckets),
            idx < self.buckets@.len(),
    {
        ((key.key.0[0] ^ key.key.0[1] ^ (key.arena.0 as u64)) as usize) % self.num_buckets
    }

    pub closed spec fn view(&self) -> Map<ScopedKey, CatalogEntry> {
        Map::new(
            self._positions@.dom(),
            |k: ScopedKey|
                {
                    let b = Self::bucket_index_spec(k, self.num_buckets) as int;
                    self.buckets@[b]@[self._positions@[k] as int].1
                },
        )
    }

    pub open spec fn valid_tier_slots_seq(slots: Seq<(ArenaId, u8)>, num_tiers: usize) -> bool {
        &&& num_tiers <= MAX_TIERS
        &&& slots.len() == num_tiers
        &&& forall|t: int|
            0 <= t < num_tiers ==> ((#[trigger] slots[t]).1 as usize) < MAX_ARENA_SLOTS
        &&& forall|t1: int, t2: int|
            0 <= t1 < num_tiers && 0 <= t2 < num_tiers && t1 != t2 ==> #[trigger] slots[t1]
                != #[trigger] slots[t2]
    }

    pub closed spec fn indexed(&self) -> bool {
        &&& Self::valid_tier_slots_seq(self.tier_slots@, self.num_tiers)
        &&& self.num_buckets > 0
        &&& self.buckets@.len() == self.num_buckets
        &&& forall|k: ScopedKey| #[trigger]
            self._positions@.contains_key(k) ==> {
                let b = Self::bucket_index_spec(k, self.num_buckets) as int;
                let i = self._positions@[k] as int;
                &&& i < self.buckets@[b]@.len()
                &&& self.buckets@[b]@[i].0 == k
            }
        &&& forall|b: int, i: int|
            0 <= b < self.num_buckets && 0 <= i < self.buckets@[b]@.len() ==> {
                let k = (#[trigger] self.buckets@[b]@[i]).0;
                &&& Self::bucket_index_spec(k, self.num_buckets) == b
                &&& self._positions@.contains_key(k)
                &&& self._positions@[k] == i
            }
    }

    pub open spec fn slot(&self, k: ScopedKey, local_slot: int) -> Option<FrameId> {
        if self.view().contains_key(k) {
            self.view()[k].slots[local_slot]
        } else {
            None
        }
    }

    pub open spec fn well_formed(&self, frames: &FrameTable) -> bool {
        self.covers(frames, None)
    }

    /// Publication can briefly leave the new frame awaiting its directory slot.
    pub open spec fn covers(&self, frames: &FrameTable, publishing: Option<FrameId>) -> bool {
        &&& self.indexed()
        &&& self.num_tiers() == frames.num_tiers_spec()
        &&& forall|k: ScopedKey, s: int|
            0 <= s < MAX_ARENA_SLOTS ==> (#[trigger] self.slot(k, s) matches Some(f) ==> {
                &&& Some(f) != publishing
                &&& f.0 < frames.metas_spec().len()
                &&& frames.meta(f).state == STATE_PUBLISHED
                &&& frames.frame(f).tier.valid(self.num_tiers())
                &&& self.tier_slot_spec(frames.frame(f).tier.index() as int) == (k.arena, s as u8)
                &&& frames.frame(f).bound_key == Some(k.key)
                &&& frames.frame(f).bound_version == Some(self.view()[k].version_spec())
            })
        &&& forall|f: FrameId|
            Some(f) != publishing && f.0 < frames.metas_spec().len() && (#[trigger] frames.meta(
                f,
            )).state == STATE_PUBLISHED ==> {
                let g = frames.frame(f);
                &&& g.bound_key.is_some()
                &&& g.tier.valid(self.num_tiers())
                &&& {
                    let (arena, local_slot) = self.tier_slot_spec(g.tier.index() as int);
                    let k = ScopedKey::new(arena, g.bound_key.unwrap());
                    self.slot(k, local_slot as int) == Some(f)
                }
            }
        &&& forall|k|
            self.view().contains_key(k) ==> exists|s: int|
                0 <= s < MAX_ARENA_SLOTS && #[trigger] self.slot(k, s).is_some()
    }

    /// Size the catalog for up to half a frame per bucket, subject to the bucket limits.
    pub fn recommended_buckets(total_frames: usize) -> (b: usize)
        ensures
            b > 0,
            DEFAULT_BUCKETS <= b <= MAX_RECOMMENDED_BUCKETS,
            b >= vstd::math::min(2 * total_frames as int, MAX_RECOMMENDED_BUCKETS as int),
            vstd::arithmetic::power2::is_pow2(b as int),
    {
        let target = if total_frames >= MAX_RECOMMENDED_BUCKETS / 2 {
            MAX_RECOMMENDED_BUCKETS
        } else {
            2 * total_frames
        };
        let mut b = DEFAULT_BUCKETS;
        let ghost mut exponent: nat = 12;
        proof {
            reveal(vstd::arithmetic::power::pow);
            assert(pow2(12) == DEFAULT_BUCKETS) by (compute);
            assert(pow2(22) == MAX_RECOMMENDED_BUCKETS) by (compute);
        }
        while b < target
            invariant
                DEFAULT_BUCKETS <= b <= MAX_RECOMMENDED_BUCKETS,
                target <= MAX_RECOMMENDED_BUCKETS,
                12 <= exponent <= 22,
                b == pow2(exponent),
                pow2(22) == MAX_RECOMMENDED_BUCKETS,
            decreases 22 - exponent,
        {
            proof {
                exponent = exponent + 1;
                lemma_pow2_unfold(exponent);
                if exponent < 22 {
                    lemma_pow2_strictly_increases(exponent, 22);
                }
            }
            b *= 2;
        }
        proof {
            lemma_pow2(exponent);
            assert(is_pow2_exists(b as int));
            is_pow2_equiv(b as int);
        }
        b
    }

    pub fn with_tier_slots(tier_slots: Vec<(ArenaId, u8)>, num_buckets: usize) -> (c: Self)
        requires
            Self::valid_tier_slots_seq(tier_slots@, tier_slots.len()),
            num_buckets > 0,
        ensures
            c.indexed(),
            c.num_tiers() == tier_slots.len(),
            c.num_buckets() == num_buckets,
            forall|t: int|
                0 <= t < c.num_tiers() ==> #[trigger] c.tier_slot_spec(t) == tier_slots@[t],
            c.view() == Map::<ScopedKey, CatalogEntry>::empty(),
    {
        let num_tiers = tier_slots.len();
        let mut buckets = Vec::<Vec<(ScopedKey, CatalogEntry)>>::with_capacity(num_buckets);
        while buckets.len() < num_buckets
            invariant
                buckets@.len() <= num_buckets,
                forall|b: int| 0 <= b < buckets@.len() ==> (#[trigger] buckets@[b])@.len() == 0,
            decreases num_buckets - buckets@.len(),
        {
            buckets.push(Vec::new());
        }
        let c = Self {
            num_tiers,
            tier_slots,
            num_buckets,
            buckets,
            _positions: Ghost(Map::empty()),
        };
        assert(c.view() =~= Map::empty());
        c
    }

    pub fn with_capacity(num_tiers: usize, num_buckets: usize) -> (c: Self)
        requires
            num_tiers <= MAX_TIERS,
            num_buckets > 0,
        ensures
            c.indexed(),
            c.num_tiers() == num_tiers,
            c.num_buckets() == num_buckets,
            c.view() == Map::<ScopedKey, CatalogEntry>::empty(),
    {
        let mut tier_slots = Vec::<(ArenaId, u8)>::with_capacity(num_tiers);
        let mut t: usize = 0;
        while t < num_tiers
            invariant
                t <= num_tiers <= MAX_TIERS,
                Self::valid_tier_slots_seq(tier_slots@, t),
                forall|j: int|
                    0 <= j < t ==> (#[trigger] tier_slots@[j]) == (
                        ArenaId((j / 3) as u16),
                        (j % 3) as u8,
                    ),
            decreases num_tiers - t,
        {
            let arena = ArenaId((t / MAX_ARENA_SLOTS) as u16);
            let local_slot = (t % MAX_ARENA_SLOTS) as u8;
            assert((t / 3) * 3 + (t % 3) == t);
            tier_slots.push((arena, local_slot));
            t += 1;
        }
        Self::with_tier_slots(tier_slots, num_buckets)
    }

    pub fn new(num_tiers: usize) -> (c: Self)
        requires
            num_tiers <= MAX_TIERS,
        ensures
            c.indexed(),
            c.num_tiers() == num_tiers,
            c.view() == Map::<ScopedKey, CatalogEntry>::empty(),
    {
        Self::with_capacity(num_tiers, DEFAULT_BUCKETS)
    }

    pub fn add_tier(&mut self, arena: ArenaId, local_slot: u8)
        requires
            old(self).indexed(),
            old(self).num_tiers() < MAX_TIERS,
            (local_slot as usize) < MAX_ARENA_SLOTS,
            forall|t: int|
                0 <= t < old(self).num_tiers() ==> #[trigger] old(self).tier_slot_spec(t) != (
                    arena,
                    local_slot,
                ),
        ensures
            final(self).indexed(),
            final(self).num_tiers() == old(self).num_tiers() + 1,
            forall|t: int|
                0 <= t < old(self).num_tiers() ==> #[trigger] final(self).tier_slot_spec(t) == old(
                    self,
                ).tier_slot_spec(t),
            final(self).tier_slot_spec(old(self).num_tiers() as int) == (arena, local_slot),
            final(self).view() == old(self).view(),
    {
        self.tier_slots.push((arena, local_slot));
        self.num_tiers = self.num_tiers + 1;
        proof {
            assert forall|t1: int, t2: int|
                0 <= t1 < self.num_tiers && 0 <= t2 < self.num_tiers && t1 != t2 implies (
            #[trigger] self.tier_slots@[t1]) != (#[trigger] self.tier_slots@[t2]) by {
                if t1 < old(self).num_tiers && t2 < old(self).num_tiers {
                    assert(old(self).tier_slots@[t1] != old(self).tier_slots@[t2]);
                } else if t1 == old(self).num_tiers {
                    assert(old(self).tier_slot_spec(t2) != (arena, local_slot));
                } else {
                    assert(old(self).tier_slot_spec(t1) != (arena, local_slot));
                }
            }
            assert(Self::valid_tier_slots_seq(self.tier_slots@, self.num_tiers));
            assert(self.view() =~= old(self).view());
        }
    }

    fn position_in_bucket(&self, b: usize, key: ScopedKey) -> (r: Option<usize>)
        requires
            self.indexed(),
            b == Self::bucket_index_spec(key, self.num_buckets),
        ensures
            r == if self._positions@.contains_key(key) {
                Some(self._positions@[key])
            } else {
                None
            },
    {
        let bucket = &self.buckets[b];
        let len = bucket.len();
        let mut idx: usize = 0;
        while idx < len
            invariant
                self.indexed(),
                b == Self::bucket_index_spec(key, self.num_buckets),
                b < self.buckets@.len(),
                bucket@ == self.buckets@[b as int]@,
                len == bucket@.len(),
                idx <= len,
                forall|j: int| 0 <= j < idx ==> (#[trigger] bucket@[j]).0 != key,
            decreases len - idx,
        {
            if bucket[idx].0.same_key(&key) {
                assert(self.buckets@[b as int]@[idx as int].0 == key);
                return Some(idx);
            }
            idx = idx + 1;
        }
        proof {
            if self._positions@.contains_key(key) {
                let pos = self._positions@[key] as int;
                assert(bucket@[pos].0 == key);
            }
        }
        None
    }

    fn position(&self, key: ScopedKey) -> (r: Option<usize>)
        requires
            self.indexed(),
        ensures
            r == if self._positions@.contains_key(key) {
                Some(self._positions@[key])
            } else {
                None
            },
    {
        let b = self.bucket_idx(&key);
        self.position_in_bucket(b, key)
    }

    pub fn lookup(&self, key: ScopedKey) -> (r: Option<&CatalogEntry>)
        requires
            self.indexed(),
        ensures
            r.is_some() == self.view().contains_key(key),
            r matches Some(entry) ==> *entry == self.view()[key],
    {
        let b = self.bucket_idx(&key);
        let i = self.position_in_bucket(b, key)?;
        Some(&self.buckets[b][i].1)
    }

    pub fn lookup_tier(&self, key: ObjectKey, tier: TierId) -> (r: Option<(VersionId, FrameId)>)
        requires
            self.indexed(),
            tier.valid(self.num_tiers()),
        ensures
            r == match self.slot(
                ScopedKey::new(self.tier_arena_spec(tier), key),
                self.tier_local_slot_spec(tier) as int,
            ) {
                Some(f) => Some(
                    (
                        self.view()[ScopedKey::new(self.tier_arena_spec(tier), key)].version_spec(),
                        f,
                    ),
                ),
                None => None,
            },
    {
        let (arena, local_slot) = self.tier_slots[tier.as_index()];
        let entry = self.lookup(ScopedKey::new(arena, key))?;
        let f = entry.slots[local_slot as usize]?;
        Some((entry.version(), f))
    }

    pub fn lookup_in_arena(&self, arena: ArenaId, key: ObjectKey, local_slot: u8) -> (r: Option<
        (VersionId, FrameId),
    >)
        requires
            self.indexed(),
            (local_slot as usize) < MAX_ARENA_SLOTS,
        ensures
            r == match self.slot(ScopedKey::new(arena, key), local_slot as int) {
                Some(f) => Some((self.view()[ScopedKey::new(arena, key)].version_spec(), f)),
                None => None,
            },
    {
        let entry = self.lookup(ScopedKey::new(arena, key))?;
        let f = entry.slots[local_slot as usize]?;
        Some((entry.version(), f))
    }

    /// Return the first available replica for `(arena, key)` following the caller-supplied
    /// `priority` order of tiers. Invalid tier IDs or tiers belonging to other arenas are skipped.
    pub fn best_replica(&self, arena: ArenaId, key: ObjectKey, priority: &[TierId]) -> (r: Option<
        (FrameId, TierId, VersionId),
    >)
        requires
            self.indexed(),
        ensures
            r matches Some((f, tier, version)) ==> {
                let scoped = ScopedKey::new(arena, key);
                &&& tier.valid(self.num_tiers())
                &&& self.tier_arena_spec(tier) == arena
                &&& self.slot(scoped, self.tier_local_slot_spec(tier) as int) == Some(f)
                &&& self.view()[scoped].version_spec() == version
                &&& exists|idx: int|
                    0 <= idx < priority.len() && #[trigger] priority[idx] == tier && forall|
                        prev: int,
                    |
                        0 <= prev < idx && (#[trigger] priority[prev]).valid(self.num_tiers())
                            && self.tier_arena_spec(priority[prev]) == arena ==> self.slot(
                            scoped,
                            self.tier_local_slot_spec(priority[prev]) as int,
                        ).is_none()
            },
            r.is_none() ==> forall|idx: int|
                0 <= idx < priority.len() && (#[trigger] priority[idx]).valid(self.num_tiers())
                    && self.tier_arena_spec(priority[idx]) == arena ==> self.slot(
                    ScopedKey::new(arena, key),
                    self.tier_local_slot_spec(priority[idx]) as int,
                ).is_none(),
    {
        let scoped = ScopedKey::new(arena, key);
        let Some(entry) = self.lookup(scoped) else {
            return None;
        };
        for i in 0..priority.len()
            invariant
                self.indexed(),
                scoped == ScopedKey::new(arena, key),
                self.view().contains_key(scoped),
                *entry == self.view()[scoped],
                forall|prev: int|
                    0 <= prev < i && (#[trigger] priority[prev]).valid(self.num_tiers())
                        && self.tier_arena_spec(priority[prev]) == arena ==> self.slot(
                        scoped,
                        self.tier_local_slot_spec(priority[prev]) as int,
                    ).is_none(),
        {
            let tier = priority[i];
            let idx = tier.as_index();
            if idx < self.num_tiers {
                let (tier_arena, local_slot) = self.tier_slots[idx];
                if tier_arena.0 == arena.0 {
                    assert(tier_arena == arena);
                    if let Some(f) = entry.slots[local_slot as usize] {
                        assert(priority[i as int] == tier);
                        return Some((f, tier, entry.version()));
                    }
                }
            }
        }
        None
    }

    fn replace_existing(&mut self, b: usize, key: ScopedKey, i: usize, value: CatalogEntry)
        requires
            old(self).indexed(),
            b == Self::bucket_index_spec(key, old(self).num_buckets),
            old(self)._positions@.contains_key(key),
            old(self)._positions@[key] == i,
        ensures
            final(self).indexed(),
            final(self).num_tiers() == old(self).num_tiers(),
            final(self).tier_slots@ == old(self).tier_slots@,
            final(self).view() == old(self).view().insert(key, value),
    {
        let ghost original = self.buckets@[b as int]@;
        self.buckets[b].set(i, (key, value));
        proof {
            let ghost updated = self.buckets@[b as int]@;
            assert forall|k: ScopedKey| #[trigger] self._positions@.contains_key(k) implies {
                let bk = Self::bucket_index_spec(k, self.num_buckets) as int;
                let idx = self._positions@[k] as int;
                &&& idx < self.buckets@[bk]@.len()
                &&& self.buckets@[bk]@[idx].0 == k
            } by {
                let bk = Self::bucket_index_spec(k, self.num_buckets) as int;
                let idx = old(self)._positions@[k] as int;
                if bk == b as int && k != key {
                    assert(original[idx].0 == k);
                    assert(original[i as int].0 == key);
                    assert(idx != i as int);
                    assert(updated[idx] == original[idx]);
                }
            }
            assert forall|b2: int, j: int|
                0 <= b2 < self.num_buckets && 0 <= j < self.buckets@[b2]@.len() implies {
                let k = (#[trigger] self.buckets@[b2]@[j]).0;
                &&& Self::bucket_index_spec(k, self.num_buckets) == b2
                &&& self._positions@.contains_key(k)
                &&& self._positions@[k] == j
            } by {
                if b2 == b as int && j != i as int {
                    assert(updated[j] == original[j]);
                    assert(old(self).buckets@[b2]@[j].0 == updated[j].0);
                }
            }
            assert(self.view() =~= old(self).view().insert(key, value)) by {
                assert forall|k: ScopedKey|
                    k != key && self._positions@.contains_key(k) implies #[trigger] self.view()[k]
                    == old(self).view()[k] by {
                    if Self::bucket_index_spec(k, self.num_buckets) == b {
                        let idx = old(self)._positions@[k] as int;
                        assert(original[idx].0 == k);
                        assert(original[i as int].0 == key);
                        assert(idx != i as int);
                    }
                }
            }
        }
    }

    fn insert_new(&mut self, b: usize, key: ScopedKey, value: CatalogEntry)
        requires
            old(self).indexed(),
            b == Self::bucket_index_spec(key, old(self).num_buckets),
            !old(self)._positions@.contains_key(key),
        ensures
            final(self).indexed(),
            final(self).num_tiers() == old(self).num_tiers(),
            final(self).tier_slots@ == old(self).tier_slots@,
            final(self).view() == old(self).view().insert(key, value),
    {
        let ghost original = self.buckets@[b as int]@;
        let i = self.buckets[b].len();
        self.buckets[b].push((key, value));
        proof {
            self._positions = Ghost(self._positions@.insert(key, i));
            let ghost updated = self.buckets@[b as int]@;
            assert forall|k: ScopedKey| #[trigger] self._positions@.contains_key(k) implies {
                let bk = Self::bucket_index_spec(k, self.num_buckets) as int;
                let idx = self._positions@[k] as int;
                &&& idx < self.buckets@[bk]@.len()
                &&& self.buckets@[bk]@[idx].0 == k
            } by {
                if k != key && Self::bucket_index_spec(k, self.num_buckets) == b {
                    let idx = old(self)._positions@[k] as int;
                    assert(original[idx].0 == k);
                    assert(updated[idx] == original[idx]);
                }
            }
            assert forall|b2: int, j: int|
                0 <= b2 < self.num_buckets && 0 <= j < self.buckets@[b2]@.len() implies {
                let k = (#[trigger] self.buckets@[b2]@[j]).0;
                &&& Self::bucket_index_spec(k, self.num_buckets) == b2
                &&& self._positions@.contains_key(k)
                &&& self._positions@[k] == j
            } by {
                if b2 != b as int {
                    let k = old(self).buckets@[b2]@[j].0;
                    assert(Self::bucket_index_spec(k, self.num_buckets) == b2);
                    assert(k != key);
                } else if j < i as int {
                    assert(updated[j] == original[j]);
                    let k = original[j].0;
                    assert(old(self).buckets@[b as int]@[j].0 == k);
                    assert(old(self)._positions@.contains_key(k));
                    assert(k != key);
                }
            }
            assert(self.view() =~= old(self).view().insert(key, value)) by {
                assert forall|k: ScopedKey|
                    k != key && self._positions@.contains_key(k) implies #[trigger] self.view()[k]
                    == old(self).view()[k] by {
                    if Self::bucket_index_spec(k, self.num_buckets) == b {
                        let idx = old(self)._positions@[k] as int;
                        assert(original[idx].0 == k);
                        assert(updated[idx] == original[idx]);
                    }
                }
            }
        }
    }

    fn remove_existing(&mut self, b: usize, key: ScopedKey, i: usize)
        requires
            old(self).indexed(),
            b == Self::bucket_index_spec(key, old(self).num_buckets),
            old(self)._positions@.contains_key(key),
            old(self)._positions@[key] == i,
        ensures
            final(self).indexed(),
            final(self).num_tiers() == old(self).num_tiers(),
            final(self).tier_slots@ == old(self).tier_slots@,
            final(self).view() == old(self).view().remove(key),
    {
        let ghost original = self.buckets@[b as int]@;
        let last = self.buckets[b].len() - 1;
        let moved = self.buckets[b][last].0;
        let _ = self.buckets[b].swap_remove(i);
        proof {
            assert(old(self).buckets@[b as int]@[last as int].0 == moved);
            assert(old(self)._positions@.contains_key(moved));
            assert(old(self)._positions@[moved] == last);
            if i != last {
                assert(moved != key);
                self._positions = Ghost(self._positions@.insert(moved, i));
            }
            self._positions = Ghost(self._positions@.remove(key));
            let ghost updated = self.buckets@[b as int]@;
            assert forall|k: ScopedKey| #[trigger] self._positions@.contains_key(k) implies {
                let bk = Self::bucket_index_spec(k, self.num_buckets) as int;
                let idx = self._positions@[k] as int;
                &&& idx < self.buckets@[bk]@.len()
                &&& self.buckets@[bk]@[idx].0 == k
            } by {
                if Self::bucket_index_spec(k, self.num_buckets) == b {
                    if i != last && k == moved {
                        assert(updated[i as int] == original[last as int]);
                    } else {
                        let idx = old(self)._positions@[k] as int;
                        assert(original[idx].0 == k);
                        assert(original[i as int].0 == key);
                        assert(idx != i as int);
                        assert(idx < last as int);
                        assert(updated[idx] == original[idx]);
                    }
                } else {
                    assert(Self::bucket_index_spec(moved, self.num_buckets) == b);
                    assert(k != moved);
                }
            }
            assert forall|b2: int, j: int|
                0 <= b2 < self.num_buckets && 0 <= j < self.buckets@[b2]@.len() implies {
                let k = (#[trigger] self.buckets@[b2]@[j]).0;
                &&& Self::bucket_index_spec(k, self.num_buckets) == b2
                &&& self._positions@.contains_key(k)
                &&& self._positions@[k] == j
            } by {
                if b2 != b as int {
                    let k = old(self).buckets@[b2]@[j].0;
                    assert(Self::bucket_index_spec(k, self.num_buckets) == b2);
                    assert(Self::bucket_index_spec(moved, self.num_buckets) == b);
                    assert(k != key && k != moved);
                } else if i != last && j == i as int {
                    assert(updated[j] == original[last as int]);
                } else {
                    assert(updated[j] == original[j]);
                    let k = original[j].0;
                    assert(old(self).buckets@[b as int]@[j].0 == k);
                    assert(old(self)._positions@.contains_key(k));
                    assert(k != key && k != moved);
                }
            }
            assert(self.view() =~= old(self).view().remove(key)) by {
                assert forall|k: ScopedKey|
                    k != key && self._positions@.contains_key(k) implies #[trigger] self.view()[k]
                    == old(self).view()[k] by {
                    if Self::bucket_index_spec(k, self.num_buckets) == b {
                        if i != last && k == moved {
                            assert(updated[i as int] == original[last as int]);
                        } else {
                            let idx = old(self)._positions@[k] as int;
                            assert(original[idx].0 == k);
                            assert(updated[idx] == original[idx]);
                        }
                    } else {
                        assert(Self::bucket_index_spec(moved, self.num_buckets) == b);
                        assert(k != moved);
                    }
                }
            }
        }
    }

    /// Edit one full scoped key while keeping every collider at its logical key.
    pub(super) fn set_entry(&mut self, key: ScopedKey, entry: Option<CatalogEntry>)
        requires
            old(self).indexed(),
        ensures
            final(self).indexed(),
            final(self).num_tiers() == old(self).num_tiers(),
            final(self).tier_slots_spec() == old(self).tier_slots_spec(),
            final(self).view() == match entry {
                Some(value) => old(self).view().insert(key, value),
                None => old(self).view().remove(key),
            },
    {
        let b = self.bucket_idx(&key);
        match (self.position_in_bucket(b, key), entry) {
            (Some(i), Some(value)) => self.replace_existing(b, key, i, value),
            (None, Some(value)) => self.insert_new(b, key, value),
            (Some(i), None) => self.remove_existing(b, key, i),
            (None, None) => {
                assert(self.view() =~= old(self).view().remove(key));
            },
        }
    }
}

} // verus!
const _: () = assert!(
    core::mem::size_of::<CatalogEntry>() == 32 && core::mem::align_of::<CatalogEntry>() == 8
);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn low_half_collisions_and_custom_tier_priority() {
        let tier_dram = TierId(0);
        let tier_nvme = TierId(1);
        let tier_custom = TierId(2);
        let tier_other_arena = TierId(3);
        let mut catalog = Catalog::with_tier_slots(
            vec![
                (ArenaId::DEFAULT, 0),
                (ArenaId::DEFAULT, 1),
                (ArenaId::DEFAULT, 2),
                (ArenaId(1), 0),
            ],
            DEFAULT_BUCKETS,
        );
        let keys = [
            ObjectKey([0x1234, 0x5678, 1, 2]),
            ObjectKey([0x1234, 0x5678, 1, 3]),
            ObjectKey([0x1234, 0x5678, 4, 2]),
            ObjectKey([0x1234 ^ 0xAAAA, 0x5678 ^ 0xAAAA, 7, 8]),
            ObjectKey([0x0234, 0x5678, 9, 10]),
        ];
        let expected_bucket = catalog.bucket_idx(&ScopedKey::new(ArenaId::DEFAULT, keys[0]));
        for key in keys {
            assert_eq!(
                catalog.bucket_idx(&ScopedKey::new(ArenaId::DEFAULT, key)),
                expected_bucket
            );
        }
        for (i, key) in keys.into_iter().enumerate() {
            let scoped = ScopedKey::new(ArenaId::DEFAULT, key);
            let slots = [
                Some(FrameId(i as u32)),
                Some(FrameId(10 + i as u32)),
                Some(FrameId(20 + i as u32)),
            ];
            let version = VersionId {
                origin_node: 0,
                seq: i as u64 + 1,
            };
            catalog.set_entry(scoped, Some(CatalogEntry::with_version(version, slots)));
        }
        assert_eq!(catalog.buckets[expected_bucket].len(), keys.len());
        assert!(catalog
            .lookup(ScopedKey::new(
                ArenaId::DEFAULT,
                ObjectKey([0x1234, 0x5678, 8, 9])
            ))
            .is_none());
        catalog.set_entry(ScopedKey::new(ArenaId::DEFAULT, keys[1]), None);
        assert!(catalog
            .lookup(ScopedKey::new(ArenaId::DEFAULT, keys[1]))
            .is_none());
        for i in [0usize, 2, 3, 4] {
            let scoped = ScopedKey::new(ArenaId::DEFAULT, keys[i]);
            let version = VersionId {
                origin_node: 0,
                seq: i as u64 + 1,
            };
            assert_eq!(
                catalog.best_replica(
                    ArenaId::DEFAULT,
                    keys[i],
                    &[
                        TierId(99),
                        tier_other_arena,
                        tier_custom,
                        tier_dram,
                        tier_nvme
                    ]
                ),
                Some((FrameId(20 + i as u32), tier_custom, version))
            );
            assert_eq!(
                catalog.best_replica(
                    ArenaId::DEFAULT,
                    keys[i],
                    &[TierId(5), tier_dram, tier_nvme]
                ),
                Some((FrameId(i as u32), tier_dram, version))
            );
            let mut entry = *catalog.lookup(scoped).unwrap();
            entry.slots[0] = None;
            catalog.set_entry(scoped, Some(entry));
            assert_eq!(
                catalog.best_replica(ArenaId::DEFAULT, keys[i], &[tier_dram, tier_nvme]),
                Some((FrameId(10 + i as u32), tier_nvme, version))
            );
            catalog.set_entry(scoped, None);
        }
        assert_eq!(catalog.buckets.len(), DEFAULT_BUCKETS);
        assert!(catalog.buckets.iter().all(|b| b.is_empty()));
    }

    #[test]
    fn with_capacity_stress_and_empty_after_removal() {
        for num_buckets in [1usize, 16usize] {
            let mut catalog = Catalog::with_capacity(4, num_buckets);
            assert_eq!(catalog.buckets.len(), num_buckets);
            let count = 200usize;
            for i in 0..count {
                let key = ObjectKey([i as u64, (i as u64).wrapping_mul(0x9e37_79b9), 1, 2]);
                let scoped = ScopedKey::new(ArenaId::DEFAULT, key);
                let slots = [Some(FrameId(i as u32)), None, None];
                catalog.set_entry(
                    scoped,
                    Some(CatalogEntry::with_version(
                        VersionId {
                            origin_node: 1,
                            seq: i as u64 + 1,
                        },
                        slots,
                    )),
                );
            }
            // Overwrite even keys in place and verify updated version/frame.
            for i in (0..count).step_by(2) {
                let key = ObjectKey([i as u64, (i as u64).wrapping_mul(0x9e37_79b9), 1, 2]);
                let scoped = ScopedKey::new(ArenaId::DEFAULT, key);
                let slots = [None, Some(FrameId(1000 + i as u32)), None];
                catalog.set_entry(
                    scoped,
                    Some(CatalogEntry::with_version(
                        VersionId {
                            origin_node: 2,
                            seq: i as u64 + 100,
                        },
                        slots,
                    )),
                );
            }
            for i in 0..count {
                let key = ObjectKey([i as u64, (i as u64).wrapping_mul(0x9e37_79b9), 1, 2]);
                if i % 2 == 0 {
                    assert_eq!(
                        catalog.lookup_tier(key, TierId(1)),
                        Some((
                            VersionId {
                                origin_node: 2,
                                seq: i as u64 + 100
                            },
                            FrameId(1000 + i as u32),
                        ))
                    );
                    assert!(catalog.lookup_tier(key, TierId(0)).is_none());
                } else {
                    assert_eq!(
                        catalog.lookup_tier(key, TierId(0)),
                        Some((
                            VersionId {
                                origin_node: 1,
                                seq: i as u64 + 1
                            },
                            FrameId(i as u32),
                        ))
                    );
                }
            }
            // Remove in mixed order (first evens backwards, then odds forwards).
            for i in (0..count).step_by(2).rev() {
                let key = ObjectKey([i as u64, (i as u64).wrapping_mul(0x9e37_79b9), 1, 2]);
                let scoped = ScopedKey::new(ArenaId::DEFAULT, key);
                catalog.set_entry(scoped, None);
                assert!(catalog.lookup(scoped).is_none());
            }
            for i in (1..count).step_by(2) {
                let key = ObjectKey([i as u64, (i as u64).wrapping_mul(0x9e37_79b9), 1, 2]);
                let scoped = ScopedKey::new(ArenaId::DEFAULT, key);
                catalog.set_entry(scoped, None);
                assert!(catalog.lookup(scoped).is_none());
            }
            assert_eq!(catalog.buckets.len(), num_buckets);
            assert!(catalog.buckets.iter().all(|b| b.is_empty()));
        }
    }
}
