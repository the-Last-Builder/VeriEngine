//! Tenant-scoped `(TenantId, ArenaId, ObjectKey, TierId) -> SlotId` catalog
//! with exact per-`(TenantId, ArenaId, TierId)` occupancy counters and
//! cross-tenant non-interference proofs.
use crate::slot::SlotTable;
use crate::types::{
    ArenaId, MonitorError, ObjectKey, ScopedKey, SlotId, TenantId, TierId, STATE_PUBLISHED,
};
use vstd::prelude::*;

verus! {

pub const DEFAULT_CATALOG_BUCKETS: usize = 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CatalogKey {
    pub scoped: ScopedKey,
    pub tier: TierId,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UsageKey {
    pub tenant: TenantId,
    pub arena: ArenaId,
    pub tier: TierId,
}

impl CatalogKey {
    pub open spec fn usage_key(self) -> UsageKey {
        UsageKey { tenant: self.scoped.tenant, arena: self.scoped.arena, tier: self.tier }
    }

    pub fn same_catalog_key(&self, other: &Self) -> (eq: bool)
        ensures
            eq == (*self == *other),
    {
        self.tier.0 == other.tier.0 && self.scoped.same_scoped_key(&other.scoped)
    }
}

impl UsageKey {
    pub fn same_usage_key(&self, other: &Self) -> (eq: bool)
        ensures
            eq == (*self == *other),
    {
        self.tenant.0 == other.tenant.0 && self.arena.0 == other.arena.0 && self.tier.0
            == other.tier.0
    }
}

#[verifier::opaque]
pub open spec fn bucket_index_spec(k: CatalogKey, num_buckets: usize) -> usize {
    let h: u64 = (k.scoped.key.0[0] as u64) ^ ((k.scoped.key.0[1] as u64) << 8) ^ ((
    k.scoped.key.0[2] as u64) << 16) ^ ((k.scoped.key.0[3] as u64) << 24) ^ ((
    k.scoped.tenant.0 as u64) << 32) ^ ((k.scoped.arena.0 as u64) << 16) ^ (k.tier.0 as u64);
    ((h as usize) % num_buckets)
}

pub open spec fn keys_for_usage_in(dom: Set<CatalogKey>, uk: UsageKey) -> Set<CatalogKey> {
    dom.filter(|k: CatalogKey| k.usage_key() == uk)
}

pub struct Catalog {
    num_buckets: usize,
    buckets: Vec<Vec<(CatalogKey, SlotId)>>,
    positions: Ghost<Map<CatalogKey, usize>>,
    usage: Vec<(UsageKey, u32)>,
    usage_pos: Ghost<Map<UsageKey, usize>>,
}

impl Catalog {
    pub closed spec fn num_buckets_spec(&self) -> usize {
        self.num_buckets
    }

    pub closed spec fn view(&self) -> Map<CatalogKey, SlotId> {
        Map::new(
            self.positions@.dom(),
            |k: CatalogKey|
                {
                    let b = bucket_index_spec(k, self.num_buckets) as int;
                    self.buckets@[b]@[self.positions@[k] as int].1
                },
        )
    }

    pub closed spec fn used_frames_spec(
        &self,
        tenant: TenantId,
        arena: ArenaId,
        tier: TierId,
    ) -> u32 {
        let uk = UsageKey { tenant, arena, tier };
        if self.usage_pos@.contains_key(uk) {
            self.usage@[self.usage_pos@[uk] as int].1
        } else {
            0
        }
    }

    pub open spec fn keys_for_usage(&self, tenant: TenantId, arena: ArenaId, tier: TierId) -> Set<
        CatalogKey,
    > {
        keys_for_usage_in(self.view().dom(), UsageKey { tenant, arena, tier })
    }

    closed spec fn buckets_indexed(&self) -> bool {
        &&& self.num_buckets > 0
        &&& self.buckets@.len() == self.num_buckets
        &&& forall|k: CatalogKey| #[trigger]
            self.positions@.contains_key(k) ==> {
                let b = bucket_index_spec(k, self.num_buckets) as int;
                let i = self.positions@[k] as int;
                &&& 0 <= b < self.num_buckets
                &&& i < self.buckets@[b]@.len()
                &&& self.buckets@[b]@[i].0 == k
            }
        &&& forall|b: int, i: int|
            0 <= b < self.num_buckets && 0 <= i < self.buckets@[b]@.len() ==> {
                let k = (#[trigger] self.buckets@[b]@[i]).0;
                &&& bucket_index_spec(k, self.num_buckets) == b
                &&& self.positions@.contains_key(k)
                &&& self.positions@[k] == i
            }
    }

    closed spec fn usage_indexed(&self) -> bool {
        &&& forall|uk: UsageKey| #[trigger]
            self.usage_pos@.contains_key(uk) ==> {
                let i = self.usage_pos@[uk] as int;
                &&& 0 <= i < self.usage@.len()
                &&& self.usage@[i].0 == uk
            }
        &&& forall|i: int|
            0 <= i < self.usage@.len() ==> {
                let uk = (#[trigger] self.usage@[i]).0;
                &&& self.usage_pos@.contains_key(uk)
                &&& self.usage_pos@[uk] == i
            }
        &&& forall|uk: UsageKey| #[trigger]
            self.used_frames_spec(uk.tenant, uk.arena, uk.tier) as nat == keys_for_usage_in(
                self.positions@.dom(),
                uk,
            ).len()
    }

    pub closed spec fn well_formed(&self) -> bool {
        self.buckets_indexed() && self.usage_indexed()
    }

    /// Coupling invariant tying every catalog entry to a `Published` slot with
    /// matching tenant, arena, tier, and key (and vice versa).
    pub open spec fn matches_slots(&self, slots: &SlotTable) -> bool {
        &&& forall|ck: CatalogKey| #[trigger]
            self.view().contains_key(ck) ==> {
                let sid = self.view()[ck];
                &&& slots.valid_slot_id(sid)
                &&& slots.meta_spec(sid).state == STATE_PUBLISHED
                &&& slots.meta_spec(sid).tenant == ck.scoped.tenant
                &&& slots.meta_spec(sid).arena == ck.scoped.arena
                &&& slots.meta_spec(sid).tier == ck.tier
                &&& slots.meta_spec(sid).key == ck.scoped
            }
        &&& forall|s: SlotId|
            slots.valid_slot_id(s) && (#[trigger] slots.meta_spec(s)).state == STATE_PUBLISHED ==> {
                let m = slots.meta_spec(s);
                let ck = CatalogKey { scoped: m.key, tier: m.tier };
                self.view().contains_key(ck) && self.view()[ck] == s
            }
    }

    /// Cross-tenant non-interference: looking up under `tenant_a` NEVER returns
    /// a slot belonging to any other tenant.
    pub proof fn lemma_lookup_tenant_non_interference(
        &self,
        slots: &SlotTable,
        tenant_a: TenantId,
        arena: ArenaId,
        key: ObjectKey,
        tier: TierId,
    )
        requires
            self.matches_slots(slots),
        ensures
            ({
                let ck = CatalogKey { scoped: ScopedKey { tenant: tenant_a, arena, key }, tier };
                self.view().contains_key(ck) ==> slots.meta_spec(self.view()[ck]).tenant == tenant_a
            }),
    {
    }

    /// Exact occupancy theorem connecting `used_frames_spec` to catalog domain cardinality.
    pub proof fn lemma_used_frames_exact(&self, tenant: TenantId, arena: ArenaId, tier: TierId)
        requires
            self.well_formed(),
        ensures
            self.used_frames_spec(tenant, arena, tier) as nat == self.keys_for_usage(
                tenant,
                arena,
                tier,
            ).len(),
    {
        assert(self.view().dom() =~= self.positions@.dom());
        let uk = UsageKey { tenant, arena, tier };
        assert(self.used_frames_spec(uk.tenant, uk.arena, uk.tier) as nat == keys_for_usage_in(
            self.positions@.dom(),
            uk,
        ).len());
    }

    fn bucket_idx(&self, k: &CatalogKey) -> (idx: usize)
        requires
            self.num_buckets > 0,
            self.buckets@.len() == self.num_buckets,
        ensures
            idx == bucket_index_spec(*k, self.num_buckets),
            idx < self.num_buckets,
    {
        proof {
            reveal(bucket_index_spec);
        }
        let h: u64 = (k.scoped.key.0[0] as u64) ^ ((k.scoped.key.0[1] as u64) << 8) ^ ((
        k.scoped.key.0[2] as u64) << 16) ^ ((k.scoped.key.0[3] as u64) << 24) ^ ((
        k.scoped.tenant.0 as u64) << 32) ^ ((k.scoped.arena.0 as u64) << 16) ^ (k.tier.0 as u64);
        (h as usize) % self.num_buckets
    }

    pub fn new(num_buckets: usize) -> (c: Self)
        requires
            num_buckets > 0,
        ensures
            c.well_formed(),
            c.num_buckets_spec() == num_buckets,
            c.view() == Map::<CatalogKey, SlotId>::empty(),
            forall|t: TenantId, a: ArenaId, ti: TierId| #[trigger]
                c.used_frames_spec(t, a, ti) == 0,
    {
        let mut buckets: Vec<Vec<(CatalogKey, SlotId)>> = Vec::new();
        let mut i: usize = 0;
        while i < num_buckets
            invariant
                i <= num_buckets,
                buckets@.len() == i,
                forall|j: int| 0 <= j < i ==> (#[trigger] buckets@[j])@.len() == 0,
            decreases num_buckets - i,
        {
            buckets.push(Vec::new());
            i += 1;
        }
        let c = Self {
            num_buckets,
            buckets,
            positions: Ghost(Map::empty()),
            usage: Vec::new(),
            usage_pos: Ghost(Map::empty()),
        };
        proof {
            broadcast use vstd::map::group_map_lemmas, vstd::set::group_set_lemmas;

            assert(c.view() =~= Map::<CatalogKey, SlotId>::empty());
            assert forall|uk: UsageKey| #[trigger]
                c.used_frames_spec(uk.tenant, uk.arena, uk.tier) as nat == keys_for_usage_in(
                    c.positions@.dom(),
                    uk,
                ).len() by {
                assert(keys_for_usage_in(c.positions@.dom(), uk) =~= Set::empty());
            }
        }
        c
    }

    fn find_in_bucket(&self, b: usize, key: CatalogKey) -> (r: Option<usize>)
        requires
            self.buckets_indexed(),
            b == bucket_index_spec(key, self.num_buckets),
            b < self.num_buckets,
        ensures
            r == if self.positions@.contains_key(key) {
                Some(self.positions@[key])
            } else {
                None
            },
    {
        let bucket = &self.buckets[b];
        let len = bucket.len();
        let mut i: usize = 0;
        while i < len
            invariant
                i <= len,
                len == bucket@.len(),
                self.buckets_indexed(),
                b < self.num_buckets,
                b == bucket_index_spec(key, self.num_buckets),
                bucket@ == self.buckets@[b as int]@,
                forall|j: int| 0 <= j < i ==> (#[trigger] bucket@[j]).0 != key,
            decreases len - i,
        {
            if bucket[i].0.same_catalog_key(&key) {
                assert(self.buckets@[b as int]@[i as int].0 == key);
                return Some(i);
            }
            i += 1;
        }
        proof {
            if self.positions@.contains_key(key) {
                let pos = self.positions@[key] as int;
                assert(bucket@[pos].0 == key);
            }
        }
        None
    }

    pub fn lookup_scoped(&self, scoped: ScopedKey, tier: TierId) -> (r: Option<SlotId>)
        requires
            self.well_formed(),
        ensures
            ({
                let ck = CatalogKey { scoped, tier };
                r == if self.view().contains_key(ck) {
                    Some(self.view()[ck])
                } else {
                    None
                }
            }),
    {
        let ck = CatalogKey { scoped, tier };
        let b = self.bucket_idx(&ck);
        match self.find_in_bucket(b, ck) {
            Some(pos) => Some(self.buckets[b][pos].1),
            None => None,
        }
    }

    pub fn lookup(&self, tenant: TenantId, arena: ArenaId, key: ObjectKey, tier: TierId) -> (r:
        Option<SlotId>)
        requires
            self.well_formed(),
        ensures
            ({
                let ck = CatalogKey { scoped: ScopedKey { tenant, arena, key }, tier };
                r == if self.view().contains_key(ck) {
                    Some(self.view()[ck])
                } else {
                    None
                }
            }),
    {
        self.lookup_scoped(ScopedKey { tenant, arena, key }, tier)
    }

    fn find_usage_index(&self, uk: UsageKey) -> (r: Option<usize>)
        requires
            self.usage_indexed(),
        ensures
            r == if self.usage_pos@.contains_key(uk) {
                Some(self.usage_pos@[uk])
            } else {
                None
            },
    {
        let len = self.usage.len();
        let mut i: usize = 0;
        while i < len
            invariant
                i <= len,
                len == self.usage@.len(),
                self.usage_indexed(),
                forall|j: int| 0 <= j < i ==> (#[trigger] self.usage@[j]).0 != uk,
            decreases len - i,
        {
            if self.usage[i].0.same_usage_key(&uk) {
                assert(self.usage@[i as int].0 == uk);
                return Some(i);
            }
            i += 1;
        }
        proof {
            if self.usage_pos@.contains_key(uk) {
                let pos = self.usage_pos@[uk] as int;
                assert(self.usage@[pos].0 == uk);
            }
        }
        None
    }

    pub fn used_frames(&self, tenant: TenantId, arena: ArenaId, tier: TierId) -> (n: u32)
        requires
            self.well_formed(),
        ensures
            n == self.used_frames_spec(tenant, arena, tier),
    {
        let uk = UsageKey { tenant, arena, tier };
        match self.find_usage_index(uk) {
            Some(idx) => self.usage[idx].1,
            None => 0,
        }
    }

    proof fn lemma_keys_for_usage_insert(dom: Set<CatalogKey>, ck: CatalogKey, uk: UsageKey)
        requires
            !dom.contains(ck),
        ensures
            if uk == ck.usage_key() {
                keys_for_usage_in(dom.insert(ck), uk).len() == keys_for_usage_in(dom, uk).len() + 1
            } else {
                keys_for_usage_in(dom.insert(ck), uk) == keys_for_usage_in(dom, uk)
            },
    {
        broadcast use vstd::set::group_set_lemmas;

        if uk == ck.usage_key() {
            assert(keys_for_usage_in(dom.insert(ck), uk) =~= keys_for_usage_in(dom, uk).insert(ck));
            assert(!keys_for_usage_in(dom, uk).contains(ck));
        } else {
            assert(keys_for_usage_in(dom.insert(ck), uk) =~= keys_for_usage_in(dom, uk));
        }
    }

    proof fn lemma_keys_for_usage_remove(dom: Set<CatalogKey>, ck: CatalogKey, uk: UsageKey)
        requires
            dom.contains(ck),
        ensures
            if uk == ck.usage_key() {
                keys_for_usage_in(dom, uk).len() > 0 && keys_for_usage_in(dom.remove(ck), uk).len()
                    == keys_for_usage_in(dom, uk).len() - 1
            } else {
                keys_for_usage_in(dom.remove(ck), uk) == keys_for_usage_in(dom, uk)
            },
    {
        broadcast use vstd::set::group_set_lemmas;

        if uk == ck.usage_key() {
            assert(keys_for_usage_in(dom, uk).contains(ck));
            assert(keys_for_usage_in(dom.remove(ck), uk) =~= keys_for_usage_in(dom, uk).remove(ck));
        } else {
            assert(keys_for_usage_in(dom.remove(ck), uk) =~= keys_for_usage_in(dom, uk));
        }
    }

    pub fn insert(&mut self, scoped: ScopedKey, tier: TierId, slot: SlotId) -> (r: Result<
        (),
        MonitorError,
    >)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            match r {
                Err(_) => *final(self) == *old(self) && (old(self).view().contains_key(
                    CatalogKey { scoped, tier },
                ) || old(self).used_frames_spec(scoped.tenant, scoped.arena, tier) == u32::MAX),
                Ok(()) => {
                    let ck = CatalogKey { scoped, tier };
                    &&& !old(self).view().contains_key(ck)
                    &&& final(self).view() == old(self).view().insert(ck, slot)
                    &&& final(self).used_frames_spec(scoped.tenant, scoped.arena, tier) == old(
                        self,
                    ).used_frames_spec(scoped.tenant, scoped.arena, tier) + 1
                    &&& forall|t: TenantId, a: ArenaId, ti: TierId|
                        (t != scoped.tenant || a != scoped.arena || ti != tier)
                            ==> #[trigger] final(self).used_frames_spec(t, a, ti) == old(
                            self,
                        ).used_frames_spec(t, a, ti)
                },
            },
    {
        let ck = CatalogKey { scoped, tier };
        let b = self.bucket_idx(&ck);
        if self.find_in_bucket(b, ck).is_some() {
            return Err(MonitorError::AlreadyExists);
        }
        let uk = UsageKey { tenant: scoped.tenant, arena: scoped.arena, tier };
        let u_idx = self.find_usage_index(uk);
        if let Some(ui) = u_idx {
            if self.usage[ui].1 == u32::MAX {
                return Err(MonitorError::CapacityExhausted);
            }
            let next_cnt = self.usage[ui].1 + 1;
            self.usage.set(ui, (uk, next_cnt));
        } else {
            let new_ui = self.usage.len();
            self.usage.push((uk, 1));
            proof {
                self.usage_pos = Ghost(self.usage_pos@.insert(uk, new_ui));
            }
        }
        let pos = self.buckets[b].len();
        self.buckets[b].push((ck, slot));
        proof {
            broadcast use vstd::map::group_map_lemmas, vstd::set::group_set_lemmas;

            let ghost old_dom = self.positions@.dom();
            self.positions = Ghost(self.positions@.insert(ck, pos));
            assert(self.positions@.dom() =~= old_dom.insert(ck));
            assert(self.view() =~= old(self).view().insert(ck, slot));
            assert forall|u: UsageKey| #[trigger]
                self.used_frames_spec(u.tenant, u.arena, u.tier) as nat == keys_for_usage_in(
                    self.positions@.dom(),
                    u,
                ).len() by {
                Self::lemma_keys_for_usage_insert(old_dom, ck, u);
                assert(old(self).used_frames_spec(u.tenant, u.arena, u.tier) as nat
                    == keys_for_usage_in(old_dom, u).len());
            }
        }
        Ok(())
    }

    pub fn remove(&mut self, scoped: ScopedKey, tier: TierId) -> (r: Result<SlotId, MonitorError>)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            match r {
                Err(_) => *final(self) == *old(self) && !old(self).view().contains_key(
                    CatalogKey { scoped, tier },
                ),
                Ok(sid) => {
                    let ck = CatalogKey { scoped, tier };
                    &&& old(self).view().contains_key(ck)
                    &&& old(self).view()[ck] == sid
                    &&& final(self).view() == old(self).view().remove(ck)
                    &&& old(self).used_frames_spec(scoped.tenant, scoped.arena, tier) > 0
                    &&& final(self).used_frames_spec(scoped.tenant, scoped.arena, tier) == old(
                        self,
                    ).used_frames_spec(scoped.tenant, scoped.arena, tier) - 1
                    &&& forall|t: TenantId, a: ArenaId, ti: TierId|
                        (t != scoped.tenant || a != scoped.arena || ti != tier)
                            ==> #[trigger] final(self).used_frames_spec(t, a, ti) == old(
                            self,
                        ).used_frames_spec(t, a, ti)
                },
            },
    {
        let ck = CatalogKey { scoped, tier };
        let b = self.bucket_idx(&ck);
        let pos = match self.find_in_bucket(b, ck) {
            Some(p) => p,
            None => return Err(MonitorError::NotFound),
        };
        let uk = UsageKey { tenant: scoped.tenant, arena: scoped.arena, tier };
        proof {
            Self::lemma_keys_for_usage_remove(self.positions@.dom(), ck, uk);
            assert(old(self).used_frames_spec(uk.tenant, uk.arena, uk.tier) as nat
                == keys_for_usage_in(self.positions@.dom(), uk).len());
            assert(self.usage_pos@.contains_key(uk));
        }
        let ui = match self.find_usage_index(uk) {
            Some(idx) => idx,
            None => return Err(MonitorError::NotFound),
        };
        let removed_slot = self.buckets[b][pos].1;
        let last_idx = self.buckets[b].len() - 1;
        let last_entry = self.buckets[b][last_idx];
        if pos != last_idx {
            self.buckets[b].set(pos, last_entry);
        }
        let _ = self.buckets[b].pop();
        let next_cnt = self.usage[ui].1 - 1;
        self.usage.set(ui, (uk, next_cnt));
        proof {
            if pos != last_idx {
                self.positions = Ghost(self.positions@.remove(ck).insert(last_entry.0, pos));
            } else {
                self.positions = Ghost(self.positions@.remove(ck));
            }
            self.lemma_remove_post(old(self), ck, b, pos, last_idx, last_entry);
        }
        Ok(removed_slot)
    }

    proof fn lemma_remove_post(
        &self,
        before: &Self,
        ck: CatalogKey,
        b: usize,
        pos: usize,
        last_idx: usize,
        last_entry: (CatalogKey, SlotId),
    )
        requires
            before.well_formed(),
            b == bucket_index_spec(ck, before.num_buckets),
            b < before.num_buckets,
            before.positions@.contains_key(ck),
            pos == before.positions@[ck],
            last_idx + 1 == before.buckets@[b as int]@.len(),
            last_entry == before.buckets@[b as int]@[last_idx as int],
            self.num_buckets == before.num_buckets,
            self.positions@ == (if pos != last_idx {
                before.positions@.remove(ck).insert(last_entry.0, pos)
            } else {
                before.positions@.remove(ck)
            }),
            self.usage_pos == before.usage_pos,
            self.usage@.len() == before.usage@.len(),
            self.buckets@.len() == before.buckets@.len(),
            forall|b2: int|
                0 <= b2 < self.num_buckets && b2 != b as int ==> self.buckets@[b2]
                    == before.buckets@[b2],
            self.buckets@[b as int]@.len() == last_idx,
            forall|j: int|
                0 <= j < last_idx ==> #[trigger] self.buckets@[b as int]@[j] == (if j
                    == pos as int {
                    last_entry
                } else {
                    before.buckets@[b as int]@[j]
                }),
            forall|i: int|
                #![trigger self.usage@[i]]
                #![trigger before.usage@[i]]
                0 <= i < self.usage@.len() ==> self.usage@[i].0 == before.usage@[i].0 && (
                self.usage@[i].1 == (if self.usage@[i].0 == ck.usage_key() {
                    (before.usage@[i].1 - 1) as u32
                } else {
                    before.usage@[i].1
                })),
        ensures
            self.well_formed(),
            self.view() == before.view().remove(ck),
            self.used_frames_spec(ck.scoped.tenant, ck.scoped.arena, ck.tier)
                == before.used_frames_spec(ck.scoped.tenant, ck.scoped.arena, ck.tier) - 1,
            forall|t: TenantId, a: ArenaId, ti: TierId|
                (t != ck.scoped.tenant || a != ck.scoped.arena || ti != ck.tier)
                    ==> #[trigger] self.used_frames_spec(t, a, ti) == before.used_frames_spec(
                    t,
                    a,
                    ti,
                ),
    {
        broadcast use vstd::map::group_map_lemmas, vstd::set::group_set_lemmas;

        let ghost old_dom = before.positions@.dom();
        let uk = ck.usage_key();
        Self::lemma_keys_for_usage_remove(old_dom, ck, uk);
        assert(before.used_frames_spec(uk.tenant, uk.arena, uk.tier) as nat == keys_for_usage_in(
            old_dom,
            uk,
        ).len());
        assert(before.usage_pos@.contains_key(uk));
        let u_idx = before.usage_pos@[uk] as int;
        assert(before.usage@[u_idx].0 == uk);
        assert(before.usage@[u_idx].1 > 0);
        assert(self.usage@[u_idx].1 == before.usage@[u_idx].1 - 1);
        if pos != last_idx {
            assert(before.buckets@[b as int]@[last_idx as int].0 == last_entry.0);
            assert(last_entry.0 != ck);
        }
        assert(self.positions@.dom() =~= old_dom.remove(ck));
        assert(self.view() =~= before.view().remove(ck));
        assert forall|u: UsageKey| #[trigger]
            self.used_frames_spec(u.tenant, u.arena, u.tier) as nat == keys_for_usage_in(
                self.positions@.dom(),
                u,
            ).len() by {
            Self::lemma_keys_for_usage_remove(old_dom, ck, u);
            assert(before.used_frames_spec(u.tenant, u.arena, u.tier) as nat == keys_for_usage_in(
                old_dom,
                u,
            ).len());
        }
    }
}

} // verus!
