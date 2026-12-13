//! Top-level verified `SlotMonitor` coordinating timelines, event fences,
//! slots, tenant-scoped catalog, read-only slabs, RDMA memory windows, remote
//! pulls, knowledge ledger, and write-once version ledger.
use crate::catalog::{Catalog, CatalogKey};
#[cfg(verus_only)]
use crate::provenance::{
    certify_ro_slab, complete_receipts, event_succeeded, lemma_complete_receipts_insert,
    preserves_slot, replica_valid, ValueProof,
};
use crate::provenance::{
    KnowledgeLedger, ShardPiece, ShareLease, SlotToken, Succeeded, UnusedEvent, UnusedEventSet,
    UnusedShare, UnusedShareSet, ValueCertificate, VersionBinding, VersionKey, VersionLedger,
};
use crate::rdma::wire_cap::{GrantCapFrame, ReleaseCapFrame, RevokeFenceFrame};
use crate::rdma::{MwId, MwSlot, MwState, MwTable, PullId, PullTable};
use crate::ro_slab::{GatherPlan, RoSlabTable};
use crate::slot::{MutTicket, PinTicket, SlotMeta, SlotTable};
#[cfg(verus_only)]
use crate::timeline::timelines_monotone;
use crate::timeline::{EventFenceTable, FenceId, FenceSlot, TimelineKind, TimelineTable};
use crate::types::{
    ArenaDescriptor, ArenaId, MonitorError, ScopedKey, SlabId, SlotId, SlotState, SubRange,
    TenantId, Ticket, TierDescriptor, TierId, TierKind, TierStats, VersionId, MAX_ARENAS,
    MAX_SLABS, MAX_TIERS, STATE_DRAINING, STATE_EMPTY, STATE_MUTABLE, STATE_PUBLISHED,
    STATE_SEALING,
};
#[cfg(verus_only)]
use vericache_tokens::history::no_access;
#[cfg(verus_only)]
use vericache_tokens::storage_domain::{splice_bytes, write_access, EventSourceKind};
use vericache_tokens::storage_domain::{
    EventSource, MemorySpace, NodeId, SlotLoc, SlotRef, TransferDomain, TransferEvent,
    TransferShare,
};
#[cfg(verus_only)]
use vericache_tokens::tracked::{Frontier, HistoryTokenTransitions};
use vericache_tokens::tracked::{HistoryTokens, Slot};
use vericache_tokens::write_once::WriteOnceTokens;
use vstd::prelude::*;
use vstd::tokens::InstanceId;
#[cfg(verus_only)]
use vstd::tokens::{ElementToken, ISetToken, KeyValueToken};

verus! {

const CERT_UNCONFIRMED: u8 = 0;

const CERT_ON_OBSERVE: u8 = 1;

const CERT_SUCCEEDED: u8 = 2;

/// Verified descriptor authorizing a copy between two slots.
pub struct CopyGrant {
    pub src_slot: SlotId,
    pub dst_slot: SlotId,
    pub src_range: SubRange,
    pub dst_range: SubRange,
    pub src_write_ticket: Ticket,
    pub dst_write_ticket: Ticket,
    pub src_ref: Ghost<SlotRef>,
    pub dst_ref: Ghost<SlotRef>,
    pub source_cert: Ghost<Option<ValueCertificate>>,
}

pub struct SlotMonitor {
    node_id: NodeId,
    arenas: Vec<ArenaDescriptor>,
    tiers: Vec<TierDescriptor>,
    next_version: u64,
    version_limit: u64,
    timelines: TimelineTable,
    fences: EventFenceTable,
    slots: SlotTable,
    slot_cert_modes: Vec<u8>,
    catalog: Catalog,
    ro_slabs: RoSlabTable,
    mws: MwTable,
    pulls: PullTable,
    instance: Tracked<HistoryTokens::Instance<TransferDomain>>,
    unused_events: Tracked<UnusedEventSet>,
    next_event_seq: Ghost<nat>,
    unused_shares: Tracked<UnusedShareSet>,
    next_share_seq: Ghost<nat>,
    ledger: Tracked<KnowledgeLedger>,
    versions: Tracked<VersionLedger>,
}

impl SlotMonitor {
    pub closed spec fn node_id_spec(&self) -> NodeId {
        self.node_id
    }

    pub closed spec fn instance_id_spec(&self) -> InstanceId {
        self.instance@.id()
    }

    pub closed spec fn version_instance_id_spec(&self) -> InstanceId {
        self.versions@.instance_id()
    }

    pub closed spec fn arena_count_spec(&self) -> nat {
        self.arenas@.len()
    }

    pub closed spec fn tier_count_spec(&self) -> nat {
        self.tiers@.len()
    }

    pub open spec fn slot_count_spec(&self) -> nat {
        self.slots_spec().len_spec()
    }

    pub open spec fn timeline_count_spec(&self) -> nat {
        self.timelines_spec().count_spec()
    }

    pub open spec fn slab_count_spec(&self) -> nat {
        self.ro_slabs_spec().count_spec()
    }

    pub closed spec fn ledger_spec(&self) -> KnowledgeLedger {
        self.ledger@
    }

    pub closed spec fn timelines_spec(&self) -> TimelineTable {
        self.timelines
    }

    pub closed spec fn slots_spec(&self) -> SlotTable {
        self.slots
    }

    pub closed spec fn catalog_spec(&self) -> Catalog {
        self.catalog
    }

    pub closed spec fn mws_spec(&self) -> MwTable {
        self.mws
    }

    pub closed spec fn pulls_spec(&self) -> PullTable {
        self.pulls
    }

    pub closed spec fn fences_spec(&self) -> EventFenceTable {
        self.fences
    }

    pub closed spec fn ro_slabs_spec(&self) -> RoSlabTable {
        self.ro_slabs
    }

    pub open spec fn identity_preserved(&self, before: &Self) -> bool {
        &&& self.node_id_spec() == before.node_id_spec()
        &&& self.instance_id_spec() == before.instance_id_spec()
        &&& self.version_instance_id_spec() == before.version_instance_id_spec()
    }

    pub open spec fn slots_locs_unchanged(&self, before: &Self) -> bool {
        &&& self.slots_spec().len_spec() == before.slots_spec().len_spec()
        &&& self.slot_count_spec() == before.slot_count_spec()
        &&& forall|s: SlotId|
            before.slots_spec().valid_slot_id(s) ==> #[trigger] self.slots_spec().slot_loc_spec(s)
                == before.slots_spec().slot_loc_spec(s)
        &&& forall|l: SlotLoc| #[trigger]
            self.slots_spec().has_loc(l) == before.slots_spec().has_loc(l)
    }

    pub open spec fn ro_slabs_unchanged(&self, before: &Self) -> bool {
        &&& self.ro_slabs_spec() == before.ro_slabs_spec()
        &&& self.slab_count_spec() == before.slab_count_spec()
    }

    pub open spec fn valid_pin(&self, pin: &PinTicket) -> bool {
        &&& self.slots_spec().valid_slot_id(pin.slot_spec())
        &&& pin.valid_for(
            self.instance_id_spec(),
            pin.slot_spec(),
            self.slots_spec().meta_spec(pin.slot_spec()).generation,
            self.slots_spec().slot_loc_spec(pin.slot_spec()),
        )
        &&& self.slots_spec().ghost_spec(pin.slot_spec()).active_pin_shares.contains(
            pin.lease_spec().share(),
        )
        &&& pin.lease_spec().frontier().readers == ISet::<TransferEvent>::empty()
    }

    pub open spec fn valid_mw_lease(&self, mw_id: MwId, lease: &ShareLease) -> bool {
        &&& self.mws_spec().valid_mw_id(mw_id)
        &&& self.mws_spec().entry_spec(mw_id).state != MwState::Free
        &&& lease.well_formed()
        &&& lease.instance_id() == self.instance_id_spec()
        &&& lease.loc() == self.slots_spec().slot_loc_spec(self.mws_spec().entry_spec(mw_id).slot)
        &&& Some(lease.share()) == self.mws_spec().ghost_spec(mw_id).share
        &&& lease.frontier().readers == ISet::<TransferEvent>::empty()
    }

    pub open spec fn pin_shares_monotone(&self, before: &Self) -> bool {
        &&& self.instance_id_spec() == before.instance_id_spec()
        &&& self.slots_spec().len_spec() >= before.slots_spec().len_spec()
        &&& forall|s: SlotId|
            before.slots_spec().valid_slot_id(s) ==> {
                &&& #[trigger] self.slots_spec().slot_loc_spec(s)
                    == before.slots_spec().slot_loc_spec(s)
                &&& (before.slots_spec().ghost_spec(s).active_pin_shares.len() > 0 ==> (
                self.slots_spec().meta_spec(s).generation == before.slots_spec().meta_spec(
                    s,
                ).generation && before.slots_spec().ghost_spec(s).active_pin_shares.subset_of(
                    self.slots_spec().ghost_spec(s).active_pin_shares,
                )))
            }
    }

    pub proof fn lemma_pin_shares_monotone_preserves_pin(&self, before: &Self, pin: &PinTicket)
        requires
            before.valid_pin(pin),
            self.pin_shares_monotone(before),
        ensures
            self.valid_pin(pin),
    {
        broadcast use vstd::set::group_set_lemmas;

        let s = pin.slot_spec();
        assert(before.slots_spec().ghost_spec(s).active_pin_shares.contains(
            pin.lease_spec().share(),
        ));
        assert(before.slots_spec().ghost_spec(s).active_pin_shares.len() > 0);
        assert(self.slots_spec().slot_loc_spec(s) == before.slots_spec().slot_loc_spec(s));
    }

    pub proof fn lemma_mws_unchanged_preserves_lease(
        &self,
        before: &Self,
        mw_id: MwId,
        lease: &ShareLease,
    )
        requires
            before.valid_mw_lease(mw_id, lease),
            self.instance_id_spec() == before.instance_id_spec(),
            self.mws_spec() == before.mws_spec(),
            self.slots_spec().len_spec() >= before.slots_spec().len_spec(),
            forall|s: SlotId|
                before.slots_spec().valid_slot_id(s) ==> #[trigger] self.slots_spec().slot_loc_spec(
                    s,
                ) == before.slots_spec().slot_loc_spec(s),
            before.well_formed(),
        ensures
            self.valid_mw_lease(mw_id, lease),
    {
        let sid = before.mws.entry_spec(mw_id).slot;
        assert(before.slots.valid_slot_id(sid));
        assert(self.slots_spec().slot_loc_spec(sid) == before.slots_spec().slot_loc_spec(sid));
    }

    pub proof fn lemma_mws_unchanged_except_preserves_lease(
        &self,
        before: &Self,
        changed: MwId,
        mw_id: MwId,
        lease: &ShareLease,
    )
        requires
            before.well_formed(),
            before.valid_mw_lease(mw_id, lease),
            mw_id != changed,
            self.instance_id_spec() == before.instance_id_spec(),
            self.mws_spec().unchanged_except(&before.mws_spec(), changed),
            self.slots_spec().len_spec() >= before.slots_spec().len_spec(),
            forall|s: SlotId|
                before.slots_spec().valid_slot_id(s) ==> #[trigger] self.slots_spec().slot_loc_spec(
                    s,
                ) == before.slots_spec().slot_loc_spec(s),
        ensures
            self.valid_mw_lease(mw_id, lease),
    {
        let sid = before.mws.entry_spec(mw_id).slot;
        assert(before.slots.valid_slot_id(sid));
        assert(self.mws_spec().entry_spec(mw_id) == before.mws_spec().entry_spec(mw_id));
        assert(self.mws_spec().ghost_spec(mw_id) == before.mws_spec().ghost_spec(mw_id));
        assert(self.slots_spec().slot_loc_spec(sid) == before.slots_spec().slot_loc_spec(sid));
    }

    closed spec fn arenas_and_tiers_ok(&self) -> bool {
        &&& self.arenas@.len() <= MAX_ARENAS
        &&& self.tiers@.len() <= MAX_TIERS
        &&& forall|i: int|
            0 <= i < self.arenas@.len() ==> {
                let a = #[trigger] self.arenas@[i];
                a.id == ArenaId(i as u16) && a.slot_bytes > 0
            }
        &&& forall|i: int|
            0 <= i < self.tiers@.len() ==> {
                let t = #[trigger] self.tiers@[i];
                t.id == TierId(i as u16) && (t.arena.0 as nat) < self.arenas@.len() && t.slot_bytes
                    == self.arenas@[t.arena.0 as int].slot_bytes
            }
        &&& forall|s: SlotId|
            #![trigger self.slots.meta_spec(s)]
            #![trigger self.slots.slot_ref_spec(s)]
            self.slots.valid_slot_id(s) ==> {
                let m = self.slots.meta_spec(s);
                (m.tier.0 as nat) < self.tiers@.len() && m.arena
                    == self.tiers@[m.tier.0 as int].arena && self.slots.slot_ref_spec(s).slot_len
                    == self.tiers@[m.tier.0 as int].slot_bytes
            }
    }

    closed spec fn events_fresh_ok(&self) -> bool {
        &&& self.unused_events@.instance_id() == self.instance@.id()
        &&& forall|src: EventSource, seq: nat|
            seq >= self.next_event_seq@ ==> #[trigger] self.unused_events@.set().contains(
                TransferEvent { observer: self.node_id, source: src, seq },
            )
        &&& complete_receipts(self.ledger@)
    }

    closed spec fn shares_fresh_ok(&self) -> bool {
        &&& self.unused_shares@.instance_id() == self.instance@.id()
        &&& forall|seq: nat|
            seq >= self.next_share_seq@ ==> #[trigger] self.unused_shares@.set().contains(
                TransferShare { owner: self.node_id, seq },
            )
        &&& forall|s: SlotId, sh: TransferShare|
            self.slots.valid_slot_id(s) && sh.owner == self.node_id && sh.seq
                >= self.next_share_seq@ ==> !#[trigger] self.slots.ghost_spec(
                s,
            ).active_pin_shares.contains(sh)
        &&& forall|s: SlotId, sh: TransferShare|
            self.slots.valid_slot_id(s) && sh.owner == self.node_id && sh.seq
                >= self.next_share_seq@ ==> !#[trigger] self.slots.ghost_spec(
                s,
            ).active_fenced_shares.contains(sh)
    }

    closed spec fn slot_cert_modes_ok(&self) -> bool {
        &&& self.slot_cert_modes@.len() == self.slots.len_spec()
        &&& forall|i: int|
            0 <= i < self.slot_cert_modes@.len() ==> {
                let sid = SlotId(i as u32);
                let mode = #[trigger] self.slot_cert_modes@[i];
                self.slots.meta_spec(sid).state == STATE_SEALING ==> {
                    let pw = self.slots.ghost_spec(sid).pending_write.unwrap();
                    &&& (mode == CERT_ON_OBSERVE ==> pw.writer.source.succeeds_on_observe())
                    &&& (mode == CERT_SUCCEEDED ==> event_succeeded(
                        self.ledger@,
                        self.node_id,
                        pw.writer,
                    ))
                }
            }
    }

    closed spec fn slots_ro_slabs_disjoint(&self) -> bool {
        forall|sl: SlabId|
            self.ro_slabs.valid_slab_id(sl) ==> !self.slots.has_loc(
                #[trigger] self.ro_slabs.slab_loc_spec(sl),
            )
    }

    closed spec fn mws_coupled_ok(&self) -> bool {
        &&& forall|m: MwId|
            #![trigger self.mws.entry_spec(m)]
            #![trigger self.mws.ghost_spec(m)]
            self.mws.valid_mw_id(m) ==> {
                let e = self.mws.entry_spec(m);
                let g = self.mws.ghost_spec(m);
                e.state != MwState::Free ==> {
                    &&& self.slots.valid_slot_id(e.slot)
                    &&& g.fence_right matches Some(fr) && g.share == Some(fr.share()) && fr.loc()
                        == self.slots.slot_loc_spec(e.slot) && self.slots.ghost_spec(
                        e.slot,
                    ).active_fenced_shares.contains(fr.share())
                }
            }
        &&& forall|m1: MwId, m2: MwId|
            self.mws.valid_mw_id(m1) && self.mws.valid_mw_id(m2) && m1 != m2
                && #[trigger] self.mws.entry_spec(m1).state != MwState::Free
                && #[trigger] self.mws.entry_spec(m2).state != MwState::Free ==> {
                self.mws.ghost_spec(m1).share != self.mws.ghost_spec(m2).share
            }
    }

    pub closed spec fn well_formed(&self) -> bool {
        let id = self.instance@.id();
        let ver_id = self.versions@.instance_id();
        &&& self.arenas_and_tiers_ok()
        &&& self.ledger@.valid(id, self.node_id)
        &&& self.versions@.well_formed()
        &&& self.versions@.node == self.node_id
        &&& self.next_version == self.versions@.next_version
        &&& self.version_limit < u64::MAX
        &&& self.events_fresh_ok()
        &&& self.shares_fresh_ok()
        &&& self.timelines.well_formed(id, self.node_id, &self.ledger@)
        &&& self.fences.well_formed(&self.timelines)
        &&& self.slots.well_formed(id, ver_id, self.node_id, &self.timelines, &self.ledger@)
        &&& self.slot_cert_modes_ok()
        &&& self.catalog.well_formed()
        &&& self.catalog.matches_slots(&self.slots)
        &&& self.ro_slabs.well_formed(id, self.node_id, &self.ledger@)
        &&& self.slots_ro_slabs_disjoint()
        &&& self.mws.well_formed(id, ver_id, self.node_id, &self.timelines)
        &&& self.pulls.well_formed(ver_id, &self.timelines)
        &&& self.mws_coupled_ok()
    }

    /// Construct a fresh `SlotMonitor` aligned with `NodeBootstrap`'s exclusive token partitions.
    pub fn new(
        node_id: NodeId,
        num_buckets: usize,
        version_quota: u64,
        Tracked(instance): Tracked<HistoryTokens::Instance<TransferDomain>>,
        Tracked(unused_events): Tracked<UnusedEventSet>,
        Tracked(unused_shares): Tracked<UnusedShareSet>,
        Tracked(version_instance): Tracked<WriteOnceTokens::Instance<VersionKey, Seq<u8>>>,
        Tracked(unused_versions): Tracked<WriteOnceTokens::unused_set<VersionKey, Seq<u8>>>,
    ) -> (m: Self)
        requires
            num_buckets > 0,
            unused_events.instance_id() == instance.id(),
            forall|e: TransferEvent|
                e.observer == node_id ==> #[trigger] unused_events.set().contains(e),
            unused_shares.instance_id() == instance.id(),
            forall|seq: nat| #[trigger]
                unused_shares.set().contains(TransferShare { owner: node_id, seq }),
            unused_versions.instance_id() == version_instance.id(),
            forall|v: u64| v >= 1 ==> #[trigger] unused_versions.set().contains((node_id, v)),
        ensures
            m.well_formed(),
            m.node_id_spec() == node_id,
            m.instance_id_spec() == instance.id(),
            m.version_instance_id_spec() == version_instance.id(),
            m.arena_count_spec() == 0,
            m.tier_count_spec() == 0,
            m.slot_count_spec() == 0,
            m.timeline_count_spec() == 0,
            m.slab_count_spec() == 0,
            m.slots_spec().len_spec() == 0,
            m.ro_slabs_spec().count_spec() == 0,
            m.timelines_spec().count_spec() == 0,
            m.fences_spec().len_spec() == 0,
            m.mws_spec().len_spec() == 0,
            m.pulls_spec().len_spec() == 0,
            forall|l: SlotLoc| !#[trigger] m.slots_spec().has_loc(l),
            forall|sl: SlabId| !#[trigger] m.ro_slabs_spec().valid_slab_id(sl),
    {
        let tracked ledger = KnowledgeLedger::empty(instance.id());
        let tracked versions = VersionLedger::from_bootstrap(
            node_id,
            version_instance,
            unused_versions,
        );
        let version_limit = if version_quota == 0 || version_quota >= u64::MAX {
            u64::MAX - 1
        } else {
            version_quota
        };
        let m = Self {
            node_id,
            arenas: Vec::new(),
            tiers: Vec::new(),
            next_version: 1,
            version_limit,
            timelines: TimelineTable::new(),
            fences: EventFenceTable::new(),
            slots: SlotTable::new(),
            slot_cert_modes: Vec::new(),
            catalog: Catalog::new(num_buckets),
            ro_slabs: RoSlabTable::new(),
            mws: MwTable::new(),
            pulls: PullTable::new(),
            instance: Tracked(instance),
            unused_events: Tracked(unused_events),
            next_event_seq: Ghost(0),
            unused_shares: Tracked(unused_shares),
            next_share_seq: Ghost(0),
            ledger: Tracked(ledger),
            versions: Tracked(versions),
        };
        proof {
            broadcast use vstd::imap::group_imap_lemmas, vstd::iset::group_iset_lemmas;

            assert forall|src: EventSource, seq: nat|
                seq >= 0 implies #[trigger] m.unused_events@.set().contains(
                TransferEvent { observer: node_id, source: src, seq },
            ) by {
                let ev = TransferEvent { observer: node_id, source: src, seq };
                assert(ev.observer == node_id);
            }
            assert(complete_receipts(m.ledger@));
        }
        m
    }

    fn take_fresh_share(&mut self) -> (fresh: Tracked<UnusedShare>)
        requires
            old(self).shares_fresh_ok(),
        ensures
            final(self).shares_fresh_ok(),
            final(self).node_id == old(self).node_id,
            final(self).arenas == old(self).arenas,
            final(self).tiers == old(self).tiers,
            final(self).next_version == old(self).next_version,
            final(self).version_limit == old(self).version_limit,
            final(self).timelines == old(self).timelines,
            final(self).fences == old(self).fences,
            final(self).slots == old(self).slots,
            final(self).slot_cert_modes == old(self).slot_cert_modes,
            final(self).catalog == old(self).catalog,
            final(self).ro_slabs == old(self).ro_slabs,
            final(self).mws == old(self).mws,
            final(self).pulls == old(self).pulls,
            final(self).instance == old(self).instance,
            final(self).unused_events == old(self).unused_events,
            final(self).next_event_seq == old(self).next_event_seq,
            final(self).ledger == old(self).ledger,
            final(self).versions == old(self).versions,
            final(self).next_share_seq@ == old(self).next_share_seq@ + 1,
            fresh@.instance_id() == old(self).instance@.id(),
            fresh@.element() == (TransferShare {
                owner: old(self).node_id,
                seq: old(self).next_share_seq@,
            }),
            forall|s: SlotId|
                old(self).slots.valid_slot_id(s) ==> !#[trigger] old(self).slots.ghost_spec(
                    s,
                ).active_pin_shares.contains(fresh@.element()) && !old(self).slots.ghost_spec(
                    s,
                ).active_fenced_shares.contains(fresh@.element()),
    {
        let tracked fresh: UnusedShare;
        proof {
            broadcast use vstd::iset::group_iset_lemmas;

            let seq = self.next_share_seq@;
            let sh = TransferShare { owner: self.node_id, seq };
            assert(self.unused_shares@.set().contains(sh));
            fresh = self.unused_shares.borrow_mut().remove(sh);
            self.next_share_seq = Ghost(seq + 1);
            assert forall|s: nat|
                s >= seq + 1 implies #[trigger] self.unused_shares@.set().contains(
                TransferShare { owner: self.node_id, seq: s },
            ) by {
                let other = TransferShare { owner: self.node_id, seq: s };
                assert(other != sh);
                assert(old(self).unused_shares@.set().contains(other));
            }
        }
        Tracked(fresh)
    }

    fn take_fresh_event(&mut self, Ghost(source): Ghost<EventSource>) -> (fresh: Tracked<
        UnusedEvent,
    >)
        requires
            old(self).events_fresh_ok(),
            old(self).ledger@.valid(old(self).instance@.id(), old(self).node_id),
        ensures
            final(self).events_fresh_ok(),
            final(self).node_id == old(self).node_id,
            final(self).arenas == old(self).arenas,
            final(self).tiers == old(self).tiers,
            final(self).next_version == old(self).next_version,
            final(self).version_limit == old(self).version_limit,
            final(self).timelines == old(self).timelines,
            final(self).fences == old(self).fences,
            final(self).slots == old(self).slots,
            final(self).slot_cert_modes == old(self).slot_cert_modes,
            final(self).catalog == old(self).catalog,
            final(self).ro_slabs == old(self).ro_slabs,
            final(self).mws == old(self).mws,
            final(self).pulls == old(self).pulls,
            final(self).instance == old(self).instance,
            final(self).unused_shares == old(self).unused_shares,
            final(self).next_share_seq == old(self).next_share_seq,
            final(self).ledger == old(self).ledger,
            final(self).versions == old(self).versions,
            final(self).next_event_seq@ == old(self).next_event_seq@ + 1,
            fresh@.instance_id() == old(self).instance@.id(),
            fresh@.element() == (TransferEvent {
                observer: old(self).node_id,
                source,
                seq: old(self).next_event_seq@,
            }),
            !old(self).ledger@.submitted.dom().contains(fresh@.element()),
    {
        let tracked fresh: UnusedEvent;
        proof {
            broadcast use vstd::iset::group_iset_lemmas;

            let seq = self.next_event_seq@;
            let ev = TransferEvent { observer: self.node_id, source, seq };
            assert(self.unused_events@.set().contains(ev));
            self.instance.borrow().unused_not_submitted(
                self.unused_events@.set(),
                self.ledger@.submitted.map(),
                self.unused_events.borrow(),
                &self.ledger.borrow().submitted,
            );
            assert(!self.ledger@.submitted.dom().contains(ev));
            fresh = self.unused_events.borrow_mut().remove(ev);
            self.next_event_seq = Ghost(seq + 1);
            assert forall|src: EventSource, s: nat|
                s >= seq + 1 implies #[trigger] self.unused_events@.set().contains(
                TransferEvent { observer: self.node_id, source: src, seq: s },
            ) by {
                let other = TransferEvent { observer: self.node_id, source: src, seq: s };
                assert(other != ev);
                assert(old(self).unused_events@.set().contains(other));
            }
        }
        Tracked(fresh)
    }

    proof fn preserve_cert_modes_ledger_extends(&self, l_before: &KnowledgeLedger)
        requires
            self.ledger@.extends(*l_before),
            self.slot_cert_modes@.len() == self.slots.len_spec(),
            forall|i: int|
                0 <= i < self.slot_cert_modes@.len() ==> {
                    let sid = SlotId(i as u32);
                    let mode = #[trigger] self.slot_cert_modes@[i];
                    self.slots.meta_spec(sid).state == STATE_SEALING ==> {
                        let pw = self.slots.ghost_spec(sid).pending_write.unwrap();
                        &&& (mode == CERT_ON_OBSERVE ==> pw.writer.source.succeeds_on_observe())
                        &&& (mode == CERT_SUCCEEDED ==> event_succeeded(
                            *l_before,
                            self.node_id,
                            pw.writer,
                        ))
                    }
                },
        ensures
            self.slot_cert_modes_ok(),
    {
        broadcast use vstd::iset::group_iset_lemmas, vstd::set::group_set_lemmas;

        KnowledgeLedger::lemma_extends_citations(*l_before, self.ledger@, self.node_id);
        assert forall|i: int| 0 <= i < self.slot_cert_modes@.len() implies {
            let sid = SlotId(i as u32);
            let mode = #[trigger] self.slot_cert_modes@[i];
            self.slots.meta_spec(sid).state == STATE_SEALING ==> {
                let pw = self.slots.ghost_spec(sid).pending_write.unwrap();
                &&& (mode == CERT_ON_OBSERVE ==> pw.writer.source.succeeds_on_observe())
                &&& (mode == CERT_SUCCEEDED ==> event_succeeded(
                    self.ledger@,
                    self.node_id,
                    pw.writer,
                ))
            }
        } by {
            let sid = SlotId(i as u32);
            let mode = self.slot_cert_modes@[i];
            if self.slots.meta_spec(sid).state == STATE_SEALING && mode == CERT_SUCCEEDED {
                let pw = self.slots.ghost_spec(sid).pending_write.unwrap();
                assert(event_succeeded(*l_before, self.node_id, pw.writer));
            }
        }
    }

    proof fn preserve_tables_timelines_only(&self, t_before: &TimelineTable)
        requires
            self.ledger@.valid(self.instance@.id(), self.node_id),
            timelines_monotone(t_before, &self.timelines),
            self.fences.well_formed(t_before),
            self.slots.well_formed(
                self.instance@.id(),
                self.versions@.instance_id(),
                self.node_id,
                t_before,
                &self.ledger@,
            ),
            self.mws.well_formed(
                self.instance@.id(),
                self.versions@.instance_id(),
                self.node_id,
                t_before,
            ),
            self.pulls.well_formed(self.versions@.instance_id(), t_before),
        ensures
            self.fences.well_formed(&self.timelines),
            self.slots.well_formed(
                self.instance@.id(),
                self.versions@.instance_id(),
                self.node_id,
                &self.timelines,
                &self.ledger@,
            ),
            self.mws.well_formed(
                self.instance@.id(),
                self.versions@.instance_id(),
                self.node_id,
                &self.timelines,
            ),
            self.pulls.well_formed(self.versions@.instance_id(), &self.timelines),
    {
        let id = self.instance@.id();
        let ver_id = self.versions@.instance_id();
        self.ledger@.lemma_extends_refl();
        self.fences.lemma_preserve_timelines_monotone(t_before, &self.timelines);
        self.slots.lemma_preserve_monotone(
            id,
            ver_id,
            self.node_id,
            t_before,
            &self.timelines,
            &self.ledger@,
            &self.ledger@,
        );
        self.mws.lemma_preserve_timelines_monotone(
            id,
            ver_id,
            self.node_id,
            t_before,
            &self.timelines,
        );
        self.pulls.lemma_preserve_timelines_monotone(ver_id, t_before, &self.timelines);
    }

    proof fn preserve_tables_after_advance(
        &self,
        t_before: &TimelineTable,
        l_before: &KnowledgeLedger,
    )
        requires
            l_before.valid(self.instance@.id(), self.node_id),
            self.ledger@.valid(self.instance@.id(), self.node_id),
            timelines_monotone(t_before, &self.timelines),
            self.ledger@.extends(*l_before),
            self.ledger@.submitted == l_before.submitted,
            self.fences.well_formed(t_before),
            self.slots.well_formed(
                self.instance@.id(),
                self.versions@.instance_id(),
                self.node_id,
                t_before,
                l_before,
            ),
            self.ro_slabs.well_formed(self.instance@.id(), self.node_id, l_before),
            self.mws.well_formed(
                self.instance@.id(),
                self.versions@.instance_id(),
                self.node_id,
                t_before,
            ),
            self.pulls.well_formed(self.versions@.instance_id(), t_before),
        ensures
            self.fences.well_formed(&self.timelines),
            self.slots.well_formed(
                self.instance@.id(),
                self.versions@.instance_id(),
                self.node_id,
                &self.timelines,
                &self.ledger@,
            ),
            self.ro_slabs.well_formed(self.instance@.id(), self.node_id, &self.ledger@),
            self.mws.well_formed(
                self.instance@.id(),
                self.versions@.instance_id(),
                self.node_id,
                &self.timelines,
            ),
            self.pulls.well_formed(self.versions@.instance_id(), &self.timelines),
    {
        let id = self.instance@.id();
        let ver_id = self.versions@.instance_id();
        self.fences.lemma_preserve_timelines_monotone(t_before, &self.timelines);
        self.slots.lemma_preserve_monotone(
            id,
            ver_id,
            self.node_id,
            t_before,
            &self.timelines,
            l_before,
            &self.ledger@,
        );
        self.ro_slabs.lemma_preserve_disjoint_writes(id, self.node_id, l_before, &self.ledger@);
        self.mws.lemma_preserve_timelines_monotone(
            id,
            ver_id,
            self.node_id,
            t_before,
            &self.timelines,
        );
        self.pulls.lemma_preserve_timelines_monotone(ver_id, t_before, &self.timelines);
    }

    // -----------------------------------------------------------------------
    // Registration: Arenas, Tiers, Timelines, Read-Only Slabs
    // -----------------------------------------------------------------------
    pub fn register_arena(&mut self, slot_bytes: u64) -> (r: Result<ArenaId, MonitorError>)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).identity_preserved(old(self)),
            final(self).slots_spec() == old(self).slots_spec(),
            final(self).slot_count_spec() == old(self).slot_count_spec(),
            final(self).tier_count_spec() == old(self).tier_count_spec(),
            final(self).timeline_count_spec() == old(self).timeline_count_spec(),
            final(self).ro_slabs_unchanged(old(self)),
            final(self).timelines_spec() == old(self).timelines_spec(),
            final(self).mws_spec() == old(self).mws_spec(),
            final(self).fences_spec() == old(self).fences_spec(),
            final(self).pulls_spec() == old(self).pulls_spec(),
            final(self).ledger_spec() == old(self).ledger_spec(),
            match r {
                Err(_) => *final(self) == *old(self),
                Ok(aid) => aid.0 as nat == old(self).arena_count_spec()
                    && final(self).arena_count_spec() == old(self).arena_count_spec() + 1,
            },
    {
        if slot_bytes == 0 {
            return Err(MonitorError::InvalidArgument);
        }
        let idx = self.arenas.len();
        if idx >= MAX_ARENAS {
            return Err(MonitorError::CapacityExhausted);
        }
        let id = ArenaId(idx as u16);
        self.arenas.push(ArenaDescriptor { id, slot_bytes });
        Ok(id)
    }

    pub fn register_tier(
        &mut self,
        arena: ArenaId,
        kind: TierKind,
        device_id: u32,
        num_slots: u32,
        Ghost(space): Ghost<MemorySpace>,
        Tracked(slot_tokens): Tracked<Map<nat, SlotToken>>,
    ) -> (r: Result<(TierId, SlotId), MonitorError>)
        requires
            old(self).well_formed(),
            forall|k: nat| k < num_slots <==> #[trigger] slot_tokens.contains_key(k),
            forall|k: nat|
                k < num_slots ==> {
                    let loc = SlotLoc { node: old(self).node_id_spec(), space, slot_index: k };
                    let tok = #[trigger] slot_tokens[k];
                    &&& tok.well_formed()
                    &&& tok.instance_id() == old(self).instance_id_spec()
                    &&& tok.loc() == loc
                    &&& tok.value() == Slot::Owned(vericache_tokens::tracked::untouched())
                    &&& !old(self).slots_spec().has_loc(loc)
                },
            forall|sl: SlabId|
                old(self).ro_slabs_spec().valid_slab_id(sl) ==> {
                    let sloc = #[trigger] old(self).ro_slabs_spec().slab_loc_spec(sl);
                    sloc.node != old(self).node_id_spec() || sloc.space != space || sloc.slot_index
                        >= num_slots
                },
        ensures
            final(self).well_formed(),
            final(self).identity_preserved(old(self)),
            final(self).arena_count_spec() == old(self).arena_count_spec(),
            final(self).timeline_count_spec() == old(self).timeline_count_spec(),
            final(self).ro_slabs_unchanged(old(self)),
            final(self).timelines_spec() == old(self).timelines_spec(),
            final(self).mws_spec() == old(self).mws_spec(),
            final(self).fences_spec() == old(self).fences_spec(),
            final(self).pulls_spec() == old(self).pulls_spec(),
            final(self).ledger_spec() == old(self).ledger_spec(),
            final(self).pin_shares_monotone(old(self)),
            match r {
                Err(_) => *final(self) == *old(self),
                Ok((tid, first)) => {
                    &&& tid.0 as nat == old(self).tier_count_spec()
                    &&& final(self).tier_count_spec() == old(self).tier_count_spec() + 1
                    &&& first.0 as nat == old(self).slot_count_spec()
                    &&& final(self).slot_count_spec() == old(self).slot_count_spec() + num_slots
                    &&& final(self).slots_spec().len_spec() == old(self).slots_spec().len_spec()
                        + num_slots
                    &&& forall|l: SlotLoc| #[trigger]
                        final(self).slots_spec().has_loc(l) <==> (old(self).slots_spec().has_loc(l)
                            || (l.node == old(self).node_id_spec() && l.space == space
                            && l.slot_index < num_slots))
                },
            },
    {
        let a_idx = arena.0 as usize;
        if a_idx >= self.arenas.len() {
            return Err(MonitorError::InvalidArena);
        }
        let t_idx = self.tiers.len();
        if t_idx >= MAX_TIERS {
            return Err(MonitorError::CapacityExhausted);
        }
        let slot_bytes = self.arenas[a_idx].slot_bytes;
        let tid = TierId(t_idx as u16);
        let ghost old_len = self.slots.len_spec();
        let first = match self.slots.append_tier_slots(
            arena,
            tid,
            slot_bytes,
            num_slots,
            Ghost(self.instance@.id()),
            Ghost(self.versions@.instance_id()),
            Ghost(self.node_id),
            Ghost(space),
            Tracked(slot_tokens),
            Ghost(&self.timelines),
            Tracked(self.ledger.borrow()),
        ) {
            Ok(f) => f,
            Err(e) => return Err(e),
        };
        self.tiers.push(TierDescriptor { id: tid, arena, kind, device_id, slot_bytes });
        let mut k: u32 = 0;
        while k < num_slots
            invariant
                k <= num_slots,
                self.slot_cert_modes@.len() == old_len + k,
                forall|j: int|
                    0 <= j < old_len ==> #[trigger] self.slot_cert_modes@[j] == old(
                        self,
                    ).slot_cert_modes@[j],
                forall|j: int|
                    old_len <= j < old_len + k ==> #[trigger] self.slot_cert_modes@[j]
                        == CERT_UNCONFIRMED,
            decreases num_slots - k,
        {
            self.slot_cert_modes.push(CERT_UNCONFIRMED);
            k += 1;
        }
        proof {
            self.slots.lemma_len_le_max(
                self.instance@.id(),
                self.versions@.instance_id(),
                self.node_id,
                &self.timelines,
                &self.ledger@,
            );
            assert forall|l: SlotLoc| #[trigger]
                self.slots.has_loc(l) <==> (old(self).slots.has_loc(l) || (l.node == self.node_id
                    && l.space == space && l.slot_index < num_slots)) by {
                if self.slots.has_loc(l) {
                    let i = choose|i: u32|
                        (i as nat) < self.slots.len_spec() && #[trigger] self.slots.slot_loc_spec(
                            SlotId(i),
                        ) == l;
                    if (i as nat) < old_len {
                        assert(old(self).slots.slot_loc_spec(SlotId(i)) == l);
                    } else {
                        assert(self.slots.meta_spec(SlotId(i)).state == STATE_EMPTY);
                        assert(self.slots.ghost_spec(SlotId(i)).slot_ref.loc == l);
                    }
                } else {
                    if old(self).slots.has_loc(l) {
                        let i = choose|i: u32|
                            (i as nat) < old_len && #[trigger] old(self).slots.slot_loc_spec(
                                SlotId(i),
                            ) == l;
                        assert(self.slots.ghost_spec(SlotId(i)) == old(self).slots.ghost_spec(
                            SlotId(i),
                        ));
                        assert(self.slots.slot_loc_spec(SlotId(i)) == l);
                    } else if l.node == self.node_id && l.space == space && l.slot_index
                        < num_slots {
                        let s = SlotId((old_len + l.slot_index) as u32);
                        assert((s.0 as nat) == old_len + l.slot_index);
                        assert(self.slots.slot_loc_spec(s) == l);
                    }
                }
            }
            assert forall|sl: SlabId| self.ro_slabs.valid_slab_id(sl) implies !self.slots.has_loc(
                #[trigger] self.ro_slabs.slab_loc_spec(sl),
            ) by {
                let loc = self.ro_slabs.slab_loc_spec(sl);
                let sloc = old(self).ro_slabs_spec().slab_loc_spec(sl);
                assert(sloc == loc);
                if self.slots.has_loc(loc) {
                    assert(!old(self).slots.has_loc(loc));
                    assert(loc.node == self.node_id && loc.space == space && loc.slot_index
                        < num_slots);
                }
            }
            assert forall|i: int| 0 <= i < self.slot_cert_modes@.len() implies {
                let sid = SlotId(i as u32);
                let mode = #[trigger] self.slot_cert_modes@[i];
                self.slots.meta_spec(sid).state == STATE_SEALING ==> {
                    let pw = self.slots.ghost_spec(sid).pending_write.unwrap();
                    &&& (mode == CERT_ON_OBSERVE ==> pw.writer.source.succeeds_on_observe())
                    &&& (mode == CERT_SUCCEEDED ==> event_succeeded(
                        self.ledger@,
                        self.node_id,
                        pw.writer,
                    ))
                }
            } by {
                let sid = SlotId(i as u32);
                if i < old_len as int {
                    assert(self.slots.meta_spec(sid) == old(self).slots.meta_spec(sid));
                    assert(self.slots.ghost_spec(sid) == old(self).slots.ghost_spec(sid));
                } else {
                    assert(self.slots.meta_spec(sid).state == STATE_EMPTY);
                }
            }
        }
        Ok((tid, first))
    }

    pub fn register_timeline(&mut self, kind: TimelineKind) -> (r: Result<u16, MonitorError>)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).identity_preserved(old(self)),
            final(self).arena_count_spec() == old(self).arena_count_spec(),
            final(self).tier_count_spec() == old(self).tier_count_spec(),
            final(self).slots_spec() == old(self).slots_spec(),
            final(self).slot_count_spec() == old(self).slot_count_spec(),
            final(self).ro_slabs_unchanged(old(self)),
            final(self).mws_spec() == old(self).mws_spec(),
            final(self).fences_spec() == old(self).fences_spec(),
            final(self).pulls_spec() == old(self).pulls_spec(),
            final(self).ledger_spec() == old(self).ledger_spec(),
            timelines_monotone(&old(self).timelines_spec(), &final(self).timelines_spec()),
            match r {
                Err(_) => *final(self) == *old(self),
                Ok(t) => t as nat == old(self).timeline_count_spec()
                    && final(self).timeline_count_spec() == old(self).timeline_count_spec() + 1
                    && final(self).timelines_spec().count_spec() == old(
                    self,
                ).timelines_spec().count_spec() + 1 && final(self).timelines_spec().kind_spec(t)
                    == kind,
            },
    {
        let ghost t_before = self.timelines;
        let t = match self.timelines.register_timeline(
            kind,
            Ghost(self.instance@.id()),
            Ghost(self.node_id),
            Tracked(self.ledger.borrow()),
        ) {
            Ok(id) => id,
            Err(e) => return Err(e),
        };
        proof {
            self.preserve_tables_timelines_only(&t_before);
        }
        Ok(t)
    }

    /// Register an immutable `ReadOnlySlab`, internally submitting, observing, and certifying
    /// its initial backing bytes under `ValueProof::ReadOnlySlab`.
    proof fn lemma_ro_slab_submit_and_certify(
        tracked inst: &HistoryTokens::Instance<TransferDomain>,
        tracked token: SlotToken,
        tracked unused_ev: UnusedEvent,
        tracked ledger: &mut KnowledgeLedger,
        node_id: NodeId,
        slab_id: SlabId,
        sref: SlotRef,
        bytes: Seq<u8>,
    ) -> (tracked out: (SlotToken, Ghost<ValueCertificate>))
        requires
            old(ledger).valid(inst.id(), node_id),
            complete_receipts(*old(ledger)),
            token.well_formed(),
            token.instance_id() == inst.id(),
            token.loc() == sref.loc,
            token.value() == Slot::Owned(vericache_tokens::tracked::untouched()),
            unused_ev.instance_id() == inst.id(),
            unused_ev.element().source.succeeds_on_observe(),
            !old(ledger).submitted.dom().contains(unused_ev.element()),
            sref.is_full(),
            bytes.len() == sref.slot_len,
        ensures
            final(ledger).valid(inst.id(), node_id),
            final(ledger).extends(*old(ledger)),
            complete_receipts(*final(ledger)),
            final(ledger).submitted.dom() == old(ledger).submitted.dom().insert(
                unused_ev.element(),
            ),
            final(ledger).submitted.map()[unused_ev.element()].access.writes
                == ISet::empty().insert(sref.loc),
            out.0.well_formed(),
            out.0.instance_id() == inst.id(),
            out.0.loc() == sref.loc,
            out.1@.slot == sref,
            out.1@.proof == (ValueProof::ReadOnlySlab { slab: slab_id, row: 0 }),
            replica_valid(*final(ledger), node_id, out.1@),
    {
        broadcast use vstd::imap::group_imap_lemmas, vstd::iset::group_iset_lemmas;

        let l_before = *ledger;
        let loc = token.loc();
        let ev = unused_ev.element();
        let owned = IMap::empty().insert(loc, vericache_tokens::tracked::untouched());
        let shares = IMap::<(SlotLoc, TransferShare), Frontier<TransferDomain>>::empty();
        let guards = IMap::<SlotLoc, TransferShare>::empty();
        let tracked reg = token.into_singleton_map();
        let tracked empty_sh = crate::provenance::ReadShareMap::empty(inst.id());
        assert(reg.map() =~= vericache_tokens::tracked::owned_slots(owned));
        assert(empty_sh.map() =~= shares);
        let tracked (Tracked(sub), Tracked(out_reg), _) = inst.submit(
            node_id,
            ev,
            write_access(sref),
            splice_bytes(sref, bytes),
            guards,
            ISet::empty(),
            ISet::empty(),
            ledger.submitted.map(),
            owned,
            shares,
            &ledger.submitted,
            &ledger.knows,
            unused_ev,
            reg,
            empty_sh,
        );
        assert(out_reg.dom() =~= ISet::empty().insert(loc));
        let tracked out_tok = SlotToken::from_singleton_map(loc, out_reg);
        ledger.record_submitted(sub);
        let l_mid = *ledger;
        lemma_complete_receipts_insert(l_before, l_mid, ev);
        let tracked knows = inst.observe(
            node_id,
            ISet::empty().insert(ev),
            ledger.submitted.map(),
            &ledger.submitted,
        );
        ledger.record_knows(knows);
        KnowledgeLedger::lemma_extends_trans(l_before, l_mid, *ledger);
        assert(ledger.submitted.dom() =~= l_before.submitted.dom().insert(ev));
        lemma_complete_receipts_insert(l_before, *ledger, ev);
        let cert = certify_ro_slab(l_before, *ledger, node_id, slab_id, 0, ev, sref, bytes);
        (out_tok, Ghost(cert))
    }

    proof fn lemma_ro_slab_preserve_tables(
        &self,
        l_before: &KnowledgeLedger,
        ev: TransferEvent,
        loc: SlotLoc,
    )
        requires
            l_before.valid(self.instance@.id(), self.node_id),
            self.ledger@.valid(self.instance@.id(), self.node_id),
            self.ledger@.extends(*l_before),
            self.ledger@.submitted.dom() == l_before.submitted.dom().insert(ev),
            self.ledger@.submitted.map()[ev].access.writes == ISet::empty().insert(loc),
            self.timelines.well_formed(self.instance@.id(), self.node_id, l_before),
            self.slots.well_formed(
                self.instance@.id(),
                self.versions@.instance_id(),
                self.node_id,
                &self.timelines,
                l_before,
            ),
            self.ro_slabs.well_formed(self.instance@.id(), self.node_id, l_before),
            !self.slots.has_loc(loc),
            forall|sl: SlabId|
                self.ro_slabs.valid_slab_id(sl) ==> #[trigger] self.ro_slabs.slab_loc_spec(sl)
                    != loc,
            self.slot_cert_modes@.len() == self.slots.len_spec(),
            forall|i: int|
                0 <= i < self.slot_cert_modes@.len() ==> {
                    let sid = SlotId(i as u32);
                    let mode = #[trigger] self.slot_cert_modes@[i];
                    self.slots.meta_spec(sid).state == STATE_SEALING ==> {
                        let pw = self.slots.ghost_spec(sid).pending_write.unwrap();
                        &&& (mode == CERT_ON_OBSERVE ==> pw.writer.source.succeeds_on_observe())
                        &&& (mode == CERT_SUCCEEDED ==> event_succeeded(
                            *l_before,
                            self.node_id,
                            pw.writer,
                        ))
                    }
                },
        ensures
            self.timelines.well_formed(self.instance@.id(), self.node_id, &self.ledger@),
            self.slots.well_formed(
                self.instance@.id(),
                self.versions@.instance_id(),
                self.node_id,
                &self.timelines,
                &self.ledger@,
            ),
            self.ro_slabs.well_formed(self.instance@.id(), self.node_id, &self.ledger@),
            self.slot_cert_modes_ok(),
    {
        broadcast use vstd::iset::group_iset_lemmas;

        let id = self.instance@.id();
        let ver_id = self.versions@.instance_id();
        self.timelines.lemma_well_formed_ledger_extends(id, self.node_id, l_before, &self.ledger@);
        assert forall|s: SlotId, e: TransferEvent|
            self.slots.valid_slot_id(s) && #[trigger] self.ledger@.submitted.dom().contains(e)
                && !l_before.submitted.dom().contains(
                e,
            ) implies !self.ledger@.submitted.map()[e].access.writes.contains(
            #[trigger] self.slots.slot_loc_spec(s),
        ) by {
            assert(e == ev);
            if self.slots.slot_loc_spec(s) == loc {
                let si = s.0;
                assert((si as nat) < self.slots.len_spec());
                assert(self.slots.slot_loc_spec(SlotId(si)) == loc);
                assert(self.slots.has_loc(loc));
            }
            assert(self.slots.slot_loc_spec(s) != loc);
        }
        self.slots.lemma_preserve_monotone(
            id,
            ver_id,
            self.node_id,
            &self.timelines,
            &self.timelines,
            l_before,
            &self.ledger@,
        );
        self.preserve_cert_modes_ledger_extends(l_before);
        assert forall|sl: SlabId, e: TransferEvent|
            self.ro_slabs.valid_slab_id(sl) && #[trigger] self.ledger@.submitted.dom().contains(e)
                && !l_before.submitted.dom().contains(
                e,
            ) implies !self.ledger@.submitted.map()[e].access.writes.contains(
            #[trigger] self.ro_slabs.slab_loc_spec(sl),
        ) by {
            assert(e == ev);
            assert(self.ro_slabs.slab_loc_spec(sl) != loc);
        }
        self.ro_slabs.lemma_preserve_disjoint_writes(id, self.node_id, l_before, &self.ledger@);
    }

    pub fn register_ro_slab(
        &mut self,
        num_rows: u64,
        row_bytes: u64,
        backing_kind: TierKind,
        Ghost(space): Ghost<MemorySpace>,
        Tracked(token): Tracked<SlotToken>,
        Ghost(bytes): Ghost<Seq<u8>>,
    ) -> (r: Result<SlabId, MonitorError>)
        requires
            old(self).well_formed(),
            token.well_formed(),
            token.instance_id() == old(self).instance_id_spec(),
            token.loc() == (SlotLoc { node: old(self).node_id_spec(), space, slot_index: 0 }),
            token.value() == Slot::Owned(vericache_tokens::tracked::untouched()),
            !old(self).slots_spec().has_loc(token.loc()),
            forall|sl: SlabId|
                old(self).ro_slabs_spec().valid_slab_id(sl) ==> #[trigger] old(
                    self,
                ).ro_slabs_spec().slab_loc_spec(sl) != token.loc(),
            bytes.len() == (num_rows as nat) * (row_bytes as nat),
        ensures
            final(self).well_formed(),
            final(self).identity_preserved(old(self)),
            final(self).arena_count_spec() == old(self).arena_count_spec(),
            final(self).tier_count_spec() == old(self).tier_count_spec(),
            final(self).slots_spec() == old(self).slots_spec(),
            final(self).slot_count_spec() == old(self).slot_count_spec(),
            final(self).timeline_count_spec() == old(self).timeline_count_spec(),
            final(self).timelines_spec() == old(self).timelines_spec(),
            final(self).mws_spec() == old(self).mws_spec(),
            final(self).fences_spec() == old(self).fences_spec(),
            final(self).pulls_spec() == old(self).pulls_spec(),
            final(self).ledger_spec().extends(old(self).ledger_spec()),
            match r {
                Err(_) => final(self).ro_slabs_unchanged(old(self)),
                Ok(sid) => {
                    &&& sid.0 as nat == old(self).slab_count_spec()
                    &&& final(self).slab_count_spec() == old(self).slab_count_spec() + 1
                    &&& final(self).ro_slabs_spec().count_spec() == old(
                        self,
                    ).ro_slabs_spec().count_spec() + 1
                    &&& final(self).ro_slabs_spec().slab_loc_spec(sid) == token.loc()
                    &&& forall|i: int|
                        0 <= i < old(self).slab_count_spec()
                            ==> #[trigger] final(self).ro_slabs_spec().slab_loc_spec(
                            SlabId(i as u16),
                        ) == old(self).ro_slabs_spec().slab_loc_spec(SlabId(i as u16))
                },
            },
    {
        if self.ro_slabs.count() >= MAX_SLABS {
            return Err(MonitorError::CapacityExhausted);
        }
        if num_rows == 0 || row_bytes == 0 {
            return Err(MonitorError::InvalidArgument);
        }
        if num_rows > u64::MAX / row_bytes {
            return Err(MonitorError::InvalidRange);
        }
        proof {
            assert((num_rows as nat) * (row_bytes as nat) <= (u64::MAX / row_bytes) as nat * (
            row_bytes as nat)) by (nonlinear_arith)
                requires
                    num_rows <= u64::MAX / row_bytes,
                    row_bytes > 0,
            ;
            assert(((u64::MAX / row_bytes) as nat) * (row_bytes as nat) <= u64::MAX as nat)
                by (nonlinear_arith)
                requires
                    row_bytes > 0,
            ;
        }
        let total_bytes: u64 = num_rows * row_bytes;
        let ghost l_before = self.ledger@;
        let ghost slab_id = SlabId(self.ro_slabs.count_spec() as u16);
        let ghost sref = SlotRef::full(token.loc(), total_bytes);
        let Tracked(unused_ev) = self.take_fresh_event(Ghost(EventSourceKind::host().source(0)));
        let ghost ev = unused_ev.element();
        let tracked out_tok: SlotToken;
        let ghost cert: ValueCertificate;
        proof {
            let tracked (tok_out, Ghost(c_out)) = Self::lemma_ro_slab_submit_and_certify(
                self.instance.borrow(),
                token,
                unused_ev,
                self.ledger.borrow_mut(),
                self.node_id,
                slab_id,
                sref,
                bytes,
            );
            out_tok = tok_out;
            cert = c_out;
            assert forall|sl: SlabId|
                self.ro_slabs.valid_slab_id(sl) implies #[trigger] self.ro_slabs.slab_loc_spec(sl)
                != sref.loc by {
                assert(old(self).ro_slabs_spec().slab_loc_spec(sl) != sref.loc);
            }
            self.lemma_ro_slab_preserve_tables(&l_before, ev, sref.loc);
        }
        let res = self.ro_slabs.register_slab(
            num_rows,
            row_bytes,
            backing_kind,
            Tracked(out_tok),
            Ghost(cert),
            Ghost(self.instance@.id()),
            Ghost(self.node_id),
            Tracked(self.ledger.borrow()),
        );
        proof {
            if let Ok(new_sid) = res {
                assert forall|sl: SlabId|
                    self.ro_slabs.valid_slab_id(sl) implies !self.slots.has_loc(
                    #[trigger] self.ro_slabs.slab_loc_spec(sl),
                ) by {
                    if sl == new_sid {
                        assert(self.ro_slabs.slab_loc_spec(sl) == token.loc());
                    } else {
                        let i = sl.0 as int;
                        assert(0 <= i < old(self).ro_slabs.count_spec());
                        assert(SlabId(i as u16) == sl);
                        assert(self.ro_slabs.slab_loc_spec(sl) == old(self).ro_slabs.slab_loc_spec(
                            sl,
                        ));
                    }
                }
            }
        }
        res
    }

    // -----------------------------------------------------------------------
    // Timelines & Event Fences
    // -----------------------------------------------------------------------
    /// Issue a zero-write synchronization ticket on `timeline` (for fences, reads, RDMA control).
    pub fn issue_sync_ticket(&mut self, timeline: u16) -> (r: Result<Ticket, MonitorError>)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).identity_preserved(old(self)),
            final(self).arena_count_spec() == old(self).arena_count_spec(),
            final(self).tier_count_spec() == old(self).tier_count_spec(),
            final(self).slots_spec() == old(self).slots_spec(),
            final(self).slot_count_spec() == old(self).slot_count_spec(),
            final(self).timeline_count_spec() == old(self).timeline_count_spec(),
            final(self).ro_slabs_unchanged(old(self)),
            final(self).mws_spec() == old(self).mws_spec(),
            final(self).fences_spec() == old(self).fences_spec(),
            final(self).pulls_spec() == old(self).pulls_spec(),
            timelines_monotone(&old(self).timelines_spec(), &final(self).timelines_spec()),
            final(self).ledger_spec().extends(old(self).ledger_spec()),
            match r {
                Err(_) => true,
                Ok(k) => k != Ticket::NONE && k.timeline == timeline
                    && final(self).timelines_spec().valid_ticket(k),
            },
    {
        let kind = match self.timelines.kind(timeline) {
            Some(k) => k,
            None => return Err(MonitorError::InvalidTimeline),
        };
        let ghost t_before = self.timelines;
        let ghost l_before = self.ledger@;
        let Tracked(unused_ev) = self.take_fresh_event(Ghost(kind.event_source(timeline)));
        let ghost ev = unused_ev.element();
        let tracked sub_tok: crate::provenance::Submitted;
        proof {
            broadcast use vstd::imap::group_imap_lemmas, vstd::iset::group_iset_lemmas;

            let owned = IMap::<SlotLoc, Frontier<TransferDomain>>::empty();
            let shares = IMap::<(SlotLoc, TransferShare), Frontier<TransferDomain>>::empty();
            let guards = IMap::<SlotLoc, TransferShare>::empty();
            let tracked reg = crate::provenance::RegionMap::empty(self.instance@.id());
            let tracked empty_sh = crate::provenance::ReadShareMap::empty(self.instance@.id());
            assert(reg.map() =~= vericache_tokens::tracked::owned_slots(owned));
            assert(empty_sh.map() =~= shares);
            let tracked (Tracked(sub), _, _) = self.instance.borrow().submit(
                self.node_id,
                ev,
                no_access(),
                |_, _| true,
                guards,
                ISet::empty(),
                ISet::empty(),
                self.ledger@.submitted.map(),
                owned,
                shares,
                &self.ledger.borrow().submitted,
                &self.ledger.borrow().knows,
                unused_ev,
                reg,
                empty_sh,
            );
            sub_tok = sub;
        }
        let k = match self.timelines.issue_ticket(
            timeline,
            Ghost(ev),
            Tracked(sub_tok),
            Tracked(self.ledger.borrow_mut()),
            Ghost(self.node_id),
        ) {
            Ok(tk) => tk,
            Err(e) => return Err(e),
        };
        proof {
            broadcast use vstd::imap::group_imap_lemmas, vstd::iset::group_iset_lemmas;

            let id = self.instance@.id();
            let ver_id = self.versions@.instance_id();
            lemma_complete_receipts_insert(l_before, self.ledger@, ev);
            self.fences.lemma_preserve_timelines_monotone(&t_before, &self.timelines);
            self.slots.lemma_preserve_monotone(
                id,
                ver_id,
                self.node_id,
                &t_before,
                &self.timelines,
                &l_before,
                &self.ledger@,
            );
            self.preserve_cert_modes_ledger_extends(&l_before);
            self.ro_slabs.lemma_preserve_disjoint_writes(
                id,
                self.node_id,
                &l_before,
                &self.ledger@,
            );
            self.mws.lemma_preserve_timelines_monotone(
                id,
                ver_id,
                self.node_id,
                &t_before,
                &self.timelines,
            );
            self.pulls.lemma_preserve_timelines_monotone(ver_id, &t_before, &self.timelines);
        }
        Ok(k)
    }

    /// Observe and advance `confirmed_seq` on `timeline` up to `new_confirmed`.
    pub fn advance_timeline_observed(&mut self, timeline: u16, new_confirmed: u64) -> (r: Result<
        (),
        MonitorError,
    >)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).identity_preserved(old(self)),
            final(self).arena_count_spec() == old(self).arena_count_spec(),
            final(self).tier_count_spec() == old(self).tier_count_spec(),
            final(self).slots_spec() == old(self).slots_spec(),
            final(self).slot_count_spec() == old(self).slot_count_spec(),
            final(self).timeline_count_spec() == old(self).timeline_count_spec(),
            final(self).ro_slabs_unchanged(old(self)),
            final(self).mws_spec() == old(self).mws_spec(),
            final(self).fences_spec() == old(self).fences_spec(),
            final(self).pulls_spec() == old(self).pulls_spec(),
            timelines_monotone(&old(self).timelines_spec(), &final(self).timelines_spec()),
            final(self).ledger_spec().extends(old(self).ledger_spec()),
            match r {
                Err(_) => *final(self) == *old(self),
                Ok(()) => final(self).timelines_spec().confirmed_seq_spec(timeline)
                    == new_confirmed,
            },
    {
        proof {
            self.timelines.lemma_well_formed_bounds(
                self.instance@.id(),
                self.node_id,
                &self.ledger@,
            );
        }
        let cur = match self.timelines.confirmed_seq(timeline) {
            Some(c) => c,
            None => return Err(MonitorError::InvalidTimeline),
        };
        let next = match self.timelines.next_seq(timeline) {
            Some(n) => n,
            None => return Err(MonitorError::InvalidTimeline),
        };
        if new_confirmed < cur || new_confirmed >= next {
            return Err(MonitorError::InvalidArgument);
        }
        let ghost t_before = self.timelines;
        let ghost l_before = self.ledger@;
        let tracked knows: crate::provenance::Knows;
        proof {
            broadcast use vstd::iset::group_iset_lemmas;

            let evs = ISet::new(
                |e: TransferEvent|
                    exists|s: u64|
                        cur < s <= new_confirmed && #[trigger] self.timelines.event_at_spec(
                            timeline,
                            s,
                        ) == e,
            );
            assert forall|e: TransferEvent| #[trigger]
                evs.contains(e) implies self.ledger@.submitted.dom().contains(e) by {
                let s = choose|s: u64|
                    cur < s <= new_confirmed && #[trigger] self.timelines.event_at_spec(timeline, s)
                        == e;
                assert(self.timelines.issued(timeline, s));
                self.timelines.lemma_issued_in_submitted(
                    self.instance@.id(),
                    self.node_id,
                    &self.ledger@,
                    timeline,
                    s,
                );
            }
            knows =
            self.instance.borrow().observe(
                self.node_id,
                evs,
                self.ledger@.submitted.map(),
                &self.ledger.borrow().submitted,
            );
            assert forall|s: u64|
                (timeline as usize) < self.timelines.count_spec() && cur < s <= new_confirmed && s
                    < next implies #[trigger] self.timelines.observed(
                timeline,
                s,
                self.node_id,
                knows,
            ) by {
                let e = self.timelines.event_at_spec(timeline, s);
                assert(evs.contains(e));
            }
        }
        if let Err(e) = self.timelines.advance_confirmed(
            timeline,
            new_confirmed,
            Tracked(knows),
            Tracked(self.ledger.borrow_mut()),
            Ghost(self.node_id),
        ) {
            return Err(e);
        }
        proof {
            self.preserve_tables_after_advance(&t_before, &l_before);
            self.preserve_cert_modes_ledger_extends(&l_before);
        }
        Ok(())
    }

    /// Out-of-order completion observation on `timeline` for `completed_seq`.
    /// When `mark_succeeded` is `true`, mints a `Succeeded` witness and marks `slot_opt`
    /// (if sealing on `(timeline, completed_seq)`) ready for `publish_slot`.
    pub fn complete_timeline_seq_observed(
        &mut self,
        timeline: u16,
        completed_seq: u64,
        mark_succeeded: bool,
        slot_opt: Option<SlotId>,
    ) -> (r: Result<u64, MonitorError>)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).identity_preserved(old(self)),
            final(self).arena_count_spec() == old(self).arena_count_spec(),
            final(self).tier_count_spec() == old(self).tier_count_spec(),
            final(self).slots_spec() == old(self).slots_spec(),
            final(self).slot_count_spec() == old(self).slot_count_spec(),
            final(self).timeline_count_spec() == old(self).timeline_count_spec(),
            final(self).ro_slabs_unchanged(old(self)),
            final(self).mws_spec() == old(self).mws_spec(),
            final(self).fences_spec() == old(self).fences_spec(),
            final(self).pulls_spec() == old(self).pulls_spec(),
            timelines_monotone(&old(self).timelines_spec(), &final(self).timelines_spec()),
            final(self).ledger_spec().extends(old(self).ledger_spec()),
            match r {
                Err(_) => *final(self) == *old(self),
                Ok(adv) => final(self).timelines_spec().confirmed_seq_spec(timeline) == old(
                    self,
                ).timelines_spec().confirmed_seq_spec(timeline) + adv,
            },
    {
        proof {
            self.timelines.lemma_well_formed_bounds(
                self.instance@.id(),
                self.node_id,
                &self.ledger@,
            );
        }
        let next = match self.timelines.next_seq(timeline) {
            Some(n) => n,
            None => return Err(MonitorError::InvalidTimeline),
        };
        if completed_seq == 0 || completed_seq >= next {
            return Err(MonitorError::InvalidTicket);
        }
        let ghost t_before = self.timelines;
        let ghost l_before = self.ledger@;
        let ghost ev = self.timelines.event_at_spec(timeline, completed_seq);
        let tracked knows: crate::provenance::Knows;
        proof {
            broadcast use vstd::iset::group_iset_lemmas;

            self.timelines.lemma_issued_in_submitted(
                self.instance@.id(),
                self.node_id,
                &self.ledger@,
                timeline,
                completed_seq,
            );
            knows =
            self.instance.borrow().observe(
                self.node_id,
                ISet::empty().insert(ev),
                self.ledger@.submitted.map(),
                &self.ledger.borrow().submitted,
            );
        }
        let adv = match self.timelines.complete_seq(
            timeline,
            completed_seq,
            Tracked(knows),
            Tracked(self.ledger.borrow_mut()),
            Ghost(self.node_id),
        ) {
            Ok(a) => a,
            Err(e) => return Err(e),
        };
        proof {
            let ghost l_mid = self.ledger@;
            if mark_succeeded {
                let tracked w = Succeeded::mint(self.instance@.id(), ev);
                self.ledger.borrow_mut().record_succeeded(w);
                KnowledgeLedger::lemma_extends_trans(l_before, l_mid, self.ledger@);
                self.timelines.lemma_well_formed_ledger_extends(
                    self.instance@.id(),
                    self.node_id,
                    &l_mid,
                    &self.ledger@,
                );
            }
            self.preserve_tables_after_advance(&t_before, &l_before);
            self.preserve_cert_modes_ledger_extends(&l_before);
        }
        if mark_succeeded {
            if let Some(sid) = slot_opt {
                if let Ok(m) = self.slots.slot_meta(sid) {
                    if m.state == STATE_SEALING && m.last_write_ticket.timeline == timeline
                        && m.last_write_ticket.seq == completed_seq {
                        let idx = sid.0 as usize;
                        self.slot_cert_modes.set(idx, CERT_SUCCEEDED);
                        proof {
                            broadcast use
                                vstd::iset::group_iset_lemmas,
                                vstd::set::group_set_lemmas,
                            ;

                            self.slots.lemma_slot_well_formed_at(
                                sid,
                                self.instance@.id(),
                                self.versions@.instance_id(),
                                self.node_id,
                                &self.timelines,
                                &self.ledger@,
                            );
                            let pw = self.slots.ghost_spec(sid).pending_write.unwrap();
                            assert(pw.writer == ev);
                            assert(self.ledger@.citations(self.node_id).contains(ev));
                            assert(self.ledger@.succeeded.contains(ev));
                            assert(event_succeeded(self.ledger@, self.node_id, pw.writer));
                        }
                    }
                }
            }
        }
        Ok(adv)
    }

    pub fn allocate_fence(&mut self, ticket: Ticket) -> (r: Result<FenceId, MonitorError>)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).identity_preserved(old(self)),
            final(self).arena_count_spec() == old(self).arena_count_spec(),
            final(self).tier_count_spec() == old(self).tier_count_spec(),
            final(self).slots_spec() == old(self).slots_spec(),
            final(self).slot_count_spec() == old(self).slot_count_spec(),
            final(self).timeline_count_spec() == old(self).timeline_count_spec(),
            final(self).ro_slabs_unchanged(old(self)),
            final(self).timelines_spec() == old(self).timelines_spec(),
            final(self).mws_spec() == old(self).mws_spec(),
            final(self).pulls_spec() == old(self).pulls_spec(),
            final(self).ledger_spec() == old(self).ledger_spec(),
            match r {
                Err(_) => *final(self) == *old(self),
                Ok(fid) => final(self).fences_spec().valid_fence_id(fid),
            },
    {
        proof {
            self.timelines.lemma_well_formed_bounds(
                self.instance@.id(),
                self.node_id,
                &self.ledger@,
            );
        }
        self.fences.allocate_fence(ticket, &self.timelines)
    }

    pub fn retain_fence(&mut self, id: FenceId) -> (r: Result<(), MonitorError>)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).identity_preserved(old(self)),
            final(self).arena_count_spec() == old(self).arena_count_spec(),
            final(self).tier_count_spec() == old(self).tier_count_spec(),
            final(self).slots_spec() == old(self).slots_spec(),
            final(self).ro_slabs_unchanged(old(self)),
            final(self).timelines_spec() == old(self).timelines_spec(),
            final(self).mws_spec() == old(self).mws_spec(),
            final(self).pulls_spec() == old(self).pulls_spec(),
            final(self).ledger_spec() == old(self).ledger_spec(),
    {
        self.fences.retain_fence(id, Ghost(&self.timelines))
    }

    pub fn release_fence(&mut self, id: FenceId) -> (r: Result<(), MonitorError>)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).identity_preserved(old(self)),
            final(self).arena_count_spec() == old(self).arena_count_spec(),
            final(self).tier_count_spec() == old(self).tier_count_spec(),
            final(self).slots_spec() == old(self).slots_spec(),
            final(self).ro_slabs_unchanged(old(self)),
            final(self).timelines_spec() == old(self).timelines_spec(),
            final(self).mws_spec() == old(self).mws_spec(),
            final(self).pulls_spec() == old(self).pulls_spec(),
            final(self).ledger_spec() == old(self).ledger_spec(),
    {
        self.fences.release_fence(id, Ghost(&self.timelines))
    }

    pub fn retire_fence(&mut self, id: FenceId) -> (r: Result<(), MonitorError>)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).identity_preserved(old(self)),
            final(self).arena_count_spec() == old(self).arena_count_spec(),
            final(self).tier_count_spec() == old(self).tier_count_spec(),
            final(self).slots_spec() == old(self).slots_spec(),
            final(self).ro_slabs_unchanged(old(self)),
            final(self).timelines_spec() == old(self).timelines_spec(),
            final(self).mws_spec() == old(self).mws_spec(),
            final(self).pulls_spec() == old(self).pulls_spec(),
            final(self).ledger_spec() == old(self).ledger_spec(),
    {
        proof {
            self.timelines.lemma_well_formed_bounds(
                self.instance@.id(),
                self.node_id,
                &self.ledger@,
            );
        }
        self.fences.retire_fence(id, &self.timelines)
    }

    pub fn validate_fence(&self, id: FenceId) -> (r: Result<Ticket, MonitorError>)
        requires
            self.well_formed(),
        ensures
            match r {
                Ok(k) => self.fences_spec().valid_fence_id(id) && k == self.fences_spec().slot_spec(
                    id.index as int,
                ).ticket,
                Err(e) => e == MonitorError::InvalidFence && !self.fences_spec().valid_fence_id(id),
            },
    {
        self.fences.validate_fence(id)
    }

    pub fn fence_slot(&self, id: FenceId) -> (r: Option<FenceSlot>)
        requires
            self.well_formed(),
        ensures
            match r {
                Some(s) => self.fences_spec().valid_fence_id(id) && s
                    == self.fences_spec().slot_spec(id.index as int),
                None => !self.fences_spec().valid_fence_id(id),
            },
    {
        self.fences.fence_slot(id)
    }

    // -----------------------------------------------------------------------
    // Slot Lifecycle, Writes, Copies & Move-Only Tickets
    // -----------------------------------------------------------------------
    pub fn alloc_mut(&mut self, tenant: TenantId, tier: TierId) -> (r: Result<
        MutTicket,
        MonitorError,
    >)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).identity_preserved(old(self)),
            final(self).arena_count_spec() == old(self).arena_count_spec(),
            final(self).tier_count_spec() == old(self).tier_count_spec(),
            final(self).slots_locs_unchanged(old(self)),
            final(self).pin_shares_monotone(old(self)),
            final(self).ro_slabs_unchanged(old(self)),
            final(self).timelines_spec() == old(self).timelines_spec(),
            final(self).mws_spec() == old(self).mws_spec(),
            final(self).fences_spec() == old(self).fences_spec(),
            final(self).pulls_spec() == old(self).pulls_spec(),
            final(self).ledger_spec() == old(self).ledger_spec(),
            match r {
                Err(_) => *final(self) == *old(self),
                Ok(tk) => final(self).slots_spec().valid_slot_id(tk.slot_spec())
                    && final(self).slots_spec().meta_spec(tk.slot_spec()).state == STATE_MUTABLE
                    && final(self).slots_spec().meta_spec(tk.slot_spec()).tenant == tenant
                    && final(self).slots_spec().meta_spec(tk.slot_spec()).tier == tier,
            },
    {
        if (tier.0 as usize) >= self.tiers.len() {
            return Err(MonitorError::InvalidTier);
        }
        let tk = match self.slots.alloc_mut(
            tenant,
            tier,
            &self.timelines,
            Ghost(self.instance@.id()),
            Ghost(self.versions@.instance_id()),
            Ghost(self.node_id),
            Tracked(self.ledger.borrow()),
        ) {
            Ok(t) => t,
            Err(e) => return Err(e),
        };
        proof {
            old(self).slots.lemma_slot_well_formed_at(
                tk.slot_spec(),
                self.instance@.id(),
                self.versions@.instance_id(),
                self.node_id,
                &self.timelines,
                &self.ledger@,
            );
            self.lemma_unchanged_except_preserves_locs_and_pins(old(self), tk.slot_spec(), false);
        }
        Ok(tk)
    }

    pub fn alloc_mut_ordered_handoff(
        &mut self,
        tenant: TenantId,
        tier: TierId,
        target_timeline: u16,
    ) -> (r: Result<MutTicket, MonitorError>)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).identity_preserved(old(self)),
            final(self).arena_count_spec() == old(self).arena_count_spec(),
            final(self).tier_count_spec() == old(self).tier_count_spec(),
            final(self).slots_locs_unchanged(old(self)),
            final(self).pin_shares_monotone(old(self)),
            final(self).ro_slabs_unchanged(old(self)),
            final(self).timelines_spec() == old(self).timelines_spec(),
            final(self).mws_spec() == old(self).mws_spec(),
            final(self).fences_spec() == old(self).fences_spec(),
            final(self).pulls_spec() == old(self).pulls_spec(),
            final(self).ledger_spec() == old(self).ledger_spec(),
            match r {
                Err(_) => *final(self) == *old(self),
                Ok(tk) => final(self).slots_spec().valid_slot_id(tk.slot_spec())
                    && final(self).slots_spec().meta_spec(tk.slot_spec()).state == STATE_MUTABLE
                    && final(self).slots_spec().meta_spec(tk.slot_spec()).tenant == tenant
                    && final(self).slots_spec().meta_spec(tk.slot_spec()).tier == tier,
            },
    {
        if (tier.0 as usize) >= self.tiers.len() {
            return Err(MonitorError::InvalidTier);
        }
        let tk = match self.slots.alloc_mut_ordered_handoff(
            tenant,
            tier,
            target_timeline,
            &self.timelines,
            Ghost(self.instance@.id()),
            Ghost(self.versions@.instance_id()),
            Ghost(self.node_id),
            Tracked(self.ledger.borrow()),
        ) {
            Ok(t) => t,
            Err(e) => return Err(e),
        };
        proof {
            old(self).slots.lemma_slot_well_formed_at(
                tk.slot_spec(),
                self.instance@.id(),
                self.versions@.instance_id(),
                self.node_id,
                &self.timelines,
                &self.ledger@,
            );
            self.lemma_unchanged_except_preserves_locs_and_pins(old(self), tk.slot_spec(), false);
        }
        Ok(tk)
    }

    proof fn lemma_unchanged_except_preserves_locs_and_pins(
        &self,
        before: &Self,
        sid: SlotId,
        preserve_sid_gen: bool,
    )
        requires
            before.well_formed(),
            self.instance_id_spec() == before.instance_id_spec(),
            self.slots.unchanged_except(&before.slots, sid),
            preserve_sid_gen ==> (self.slots.meta_spec(sid).generation == before.slots.meta_spec(
                sid,
            ).generation && before.slots.ghost_spec(sid).active_pin_shares.subset_of(
                self.slots.ghost_spec(sid).active_pin_shares,
            )),
            !preserve_sid_gen ==> before.slots.ghost_spec(sid).active_pin_shares.len() == 0,
        ensures
            self.slots_locs_unchanged(before),
            self.pin_shares_monotone(before),
    {
        broadcast use vstd::set::group_set_lemmas;

        assert forall|l: SlotLoc| #[trigger] self.slots.has_loc(l) == before.slots.has_loc(l) by {
            if self.slots.has_loc(l) {
                let i = choose|i: u32|
                    (i as nat) < self.slots.len_spec() && #[trigger] self.slots.slot_loc_spec(
                        SlotId(i),
                    ) == l;
                assert(before.slots.slot_loc_spec(SlotId(i)) == l);
            }
            if before.slots.has_loc(l) {
                let i = choose|i: u32|
                    (i as nat) < before.slots.len_spec() && #[trigger] before.slots.slot_loc_spec(
                        SlotId(i),
                    ) == l;
                assert(self.slots.slot_loc_spec(SlotId(i)) == l);
            }
        }
    }

    /// Submit a direct write for `ticket`'s mutable slot and seal (`Mutable -> Sealing`).
    /// When `tl_opt` is `None`, the write is synchronously observed and certified immediately.
    pub fn seal_mut_with_write(
        &mut self,
        ticket: MutTicket,
        key: ScopedKey,
        tl_opt: Option<u16>,
        Ghost(bytes): Ghost<Seq<u8>>,
    ) -> (r: Result<(PinTicket, Ticket), MonitorError>)
        requires
            old(self).well_formed(),
            old(self).slots_spec().valid_slot_id(ticket.slot_spec()) ==> bytes.len() == old(
                self,
            ).slots_spec().slot_ref_spec(ticket.slot_spec()).slot_len,
        ensures
            final(self).well_formed(),
            final(self).identity_preserved(old(self)),
            final(self).arena_count_spec() == old(self).arena_count_spec(),
            final(self).tier_count_spec() == old(self).tier_count_spec(),
            final(self).slots_locs_unchanged(old(self)),
            final(self).pin_shares_monotone(old(self)),
            final(self).ro_slabs_unchanged(old(self)),
            final(self).mws_spec() == old(self).mws_spec(),
            final(self).fences_spec() == old(self).fences_spec(),
            final(self).pulls_spec() == old(self).pulls_spec(),
            timelines_monotone(&old(self).timelines_spec(), &final(self).timelines_spec()),
            final(self).ledger_spec().extends(old(self).ledger_spec()),
            match r {
                Err(_) => true,
                Ok((pin, wt)) => {
                    &&& final(self).valid_pin(&pin)
                    &&& pin.slot_spec() == ticket.slot_spec()
                    &&& old(self).slots_spec().ghost_spec(pin.slot_spec()).active_pin_shares.len()
                        == 0
                    &&& final(self).slots_spec().meta_spec(pin.slot_spec()).state == STATE_SEALING
                    &&& final(self).slots_spec().meta_spec(pin.slot_spec()).key == key
                    &&& (tl_opt is None ==> wt == Ticket::NONE)
                    &&& (tl_opt matches Some(tl) ==> wt != Ticket::NONE && wt.timeline == tl
                        && final(self).timelines_spec().valid_ticket(wt))
                },
            },
    {
        let (source_g, cert_mode) = match tl_opt {
            None => (Ghost(EventSourceKind::host().source(0)), CERT_SUCCEEDED),
            Some(tl) => {
                let kind = match self.timelines.kind(tl) {
                    Some(k) => k,
                    None => {
                        proof {
                            self.lemma_unchanged_except_preserves_locs_and_pins_refl();
                        }
                        return Err(MonitorError::InvalidTimeline);
                    },
                };
                let mode = if kind.is_fifo_exec() {
                    CERT_ON_OBSERVE
                } else {
                    CERT_UNCONFIRMED
                };
                (Ghost(kind.event_source(tl)), mode)
            },
        };
        let ghost t0 = self.timelines;
        let ghost l0 = self.ledger@;
        let Tracked(unused_ev) = self.take_fresh_event(source_g);
        let Tracked(fresh_share) = self.take_fresh_share();
        let (pin, wt) = match self.slots.submit_direct_write_and_seal(
            ticket,
            key,
            tl_opt,
            Ghost(bytes),
            &mut self.timelines,
            Tracked(self.instance.borrow()),
            Tracked(unused_ev),
            Tracked(fresh_share),
            Tracked(self.ledger.borrow_mut()),
            Ghost(self.versions@.instance_id()),
            Ghost(self.node_id),
        ) {
            Ok(pair) => pair,
            Err(e) => {
                proof {
                    self.lemma_unchanged_except_preserves_locs_and_pins_refl();
                }
                return Err(e);
            },
        };
        let idx = pin.slot().0 as usize;
        self.slot_cert_modes.set(idx, cert_mode);
        proof {
            old(self).slots.lemma_slot_well_formed_at(
                pin.slot_spec(),
                self.instance@.id(),
                self.versions@.instance_id(),
                self.node_id,
                &t0,
                &l0,
            );
            self.post_write_preserve_tables(old(self), &t0, &l0, pin.slot_spec(), None);
        }
        Ok((pin, wt))
    }

    /// Submit a verified copy from a `Published` `src` slot into a `Mutable` `dst` slot and
    /// seal `dst` (`Mutable -> Sealing`), recording the read on `src`.
    pub fn copy_slot_and_seal(
        &mut self,
        src: &PinTicket,
        dst: MutTicket,
        dst_key: ScopedKey,
        src_range: SubRange,
        dst_range: SubRange,
        tl_opt: Option<u16>,
        Ghost(fallback_bytes): Ghost<Seq<u8>>,
    ) -> (r: Result<(PinTicket, Ticket), MonitorError>)
        requires
            old(self).well_formed(),
            old(self).slots_spec().valid_slot_id(dst.slot_spec()) ==> fallback_bytes.len() == old(
                self,
            ).slots_spec().slot_ref_spec(dst.slot_spec()).slot_len,
        ensures
            final(self).well_formed(),
            final(self).identity_preserved(old(self)),
            final(self).arena_count_spec() == old(self).arena_count_spec(),
            final(self).tier_count_spec() == old(self).tier_count_spec(),
            final(self).slots_locs_unchanged(old(self)),
            final(self).pin_shares_monotone(old(self)),
            final(self).ro_slabs_unchanged(old(self)),
            final(self).mws_spec() == old(self).mws_spec(),
            final(self).fences_spec() == old(self).fences_spec(),
            final(self).pulls_spec() == old(self).pulls_spec(),
            timelines_monotone(&old(self).timelines_spec(), &final(self).timelines_spec()),
            final(self).ledger_spec().extends(old(self).ledger_spec()),
            match r {
                Err(_) => true,
                Ok((pin, wt)) => {
                    &&& final(self).valid_pin(&pin)
                    &&& pin.slot_spec() == dst.slot_spec()
                    &&& old(self).slots_spec().ghost_spec(pin.slot_spec()).active_pin_shares.len()
                        == 0
                    &&& final(self).slots_spec().meta_spec(pin.slot_spec()).state == STATE_SEALING
                    &&& final(self).slots_spec().meta_spec(pin.slot_spec()).key == dst_key
                    &&& (tl_opt is None ==> wt == Ticket::NONE)
                    &&& (tl_opt matches Some(tl) ==> wt != Ticket::NONE && wt.timeline == tl
                        && final(self).timelines_spec().valid_ticket(wt))
                },
            },
    {
        let (source_g, cert_mode) = match tl_opt {
            None => (Ghost(EventSourceKind::host().source(0)), CERT_SUCCEEDED),
            Some(tl) => {
                let kind = match self.timelines.kind(tl) {
                    Some(k) => k,
                    None => {
                        proof {
                            self.lemma_unchanged_except_preserves_locs_and_pins_refl();
                        }
                        return Err(MonitorError::InvalidTimeline);
                    },
                };
                let mode = if kind.is_fifo_exec() {
                    CERT_ON_OBSERVE
                } else {
                    CERT_UNCONFIRMED
                };
                (Ghost(kind.event_source(tl)), mode)
            },
        };
        let ghost t0 = self.timelines;
        let ghost l0 = self.ledger@;
        let Tracked(unused_ev) = self.take_fresh_event(source_g);
        let Tracked(tmp_share) = self.take_fresh_share();
        let Tracked(dst_share) = self.take_fresh_share();
        let (pin, wt) = match self.slots.submit_copy_and_seal(
            src,
            dst,
            dst_key,
            src_range,
            dst_range,
            tl_opt,
            Ghost(fallback_bytes),
            &mut self.timelines,
            Tracked(self.instance.borrow()),
            Tracked(unused_ev),
            Tracked(tmp_share),
            Tracked(dst_share),
            Tracked(self.ledger.borrow_mut()),
            Ghost(self.versions@.instance_id()),
            Ghost(self.node_id),
        ) {
            Ok(pair) => pair,
            Err(e) => {
                proof {
                    self.lemma_unchanged_except_preserves_locs_and_pins_refl();
                }
                return Err(e);
            },
        };
        let idx = pin.slot().0 as usize;
        self.slot_cert_modes.set(idx, cert_mode);
        proof {
            old(self).slots.lemma_slot_well_formed_at(
                pin.slot_spec(),
                self.instance@.id(),
                self.versions@.instance_id(),
                self.node_id,
                &t0,
                &l0,
            );
            self.post_write_preserve_tables(
                old(self),
                &t0,
                &l0,
                pin.slot_spec(),
                Some(src.slot_spec()),
            );
        }
        Ok((pin, wt))
    }

    /// Submit an unsealed write event on a `Mutable` slot (e.g. `gather_ro_slab_to_host`,
    /// RDMA shard pull, or stream-fenced `free_mut`).
    pub fn submit_mut_write(&mut self, dst: &MutTicket, tl_opt: Option<u16>) -> (r: Result<
        Ticket,
        MonitorError,
    >)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).identity_preserved(old(self)),
            final(self).arena_count_spec() == old(self).arena_count_spec(),
            final(self).tier_count_spec() == old(self).tier_count_spec(),
            final(self).slots_locs_unchanged(old(self)),
            final(self).pin_shares_monotone(old(self)),
            final(self).ro_slabs_unchanged(old(self)),
            final(self).mws_spec() == old(self).mws_spec(),
            final(self).fences_spec() == old(self).fences_spec(),
            final(self).pulls_spec() == old(self).pulls_spec(),
            timelines_monotone(&old(self).timelines_spec(), &final(self).timelines_spec()),
            final(self).ledger_spec().extends(old(self).ledger_spec()),
            match r {
                Err(_) => true,
                Ok(wt) => (tl_opt is None ==> wt == Ticket::NONE) && (tl_opt matches Some(tl) ==> wt
                    != Ticket::NONE && wt.timeline == tl
                    && final(self).timelines_spec().valid_ticket(wt)),
            },
    {
        let source_g = match tl_opt {
            None => Ghost(EventSourceKind::host().source(0)),
            Some(tl) => match self.timelines.kind(tl) {
                Some(k) => Ghost(k.event_source(tl)),
                None => {
                    proof {
                        self.lemma_unchanged_except_preserves_locs_and_pins_refl();
                    }
                    return Err(MonitorError::InvalidTimeline);
                },
            },
        };
        let ghost t0 = self.timelines;
        let ghost l0 = self.ledger@;
        let Tracked(unused_ev) = self.take_fresh_event(source_g);
        let wt = match self.slots.submit_mut_write(
            dst,
            tl_opt,
            &mut self.timelines,
            Tracked(self.instance.borrow()),
            Tracked(unused_ev),
            Tracked(self.ledger.borrow_mut()),
            Ghost(self.versions@.instance_id()),
            Ghost(self.node_id),
        ) {
            Ok(k) => k,
            Err(e) => {
                proof {
                    self.lemma_unchanged_except_preserves_locs_and_pins_refl();
                }
                return Err(e);
            },
        };
        proof {
            old(self).slots.lemma_slot_well_formed_at(
                dst.slot_spec(),
                self.instance@.id(),
                self.versions@.instance_id(),
                self.node_id,
                &t0,
                &l0,
            );
            self.post_write_preserve_tables(old(self), &t0, &l0, dst.slot_spec(), None);
        }
        Ok(wt)
    }

    /// Submit an unsealed mutable-to-mutable copy event (for `PerSeq` scratch snapshots).
    pub fn submit_mut_to_mut_copy(
        &mut self,
        src: &MutTicket,
        dst: &MutTicket,
        src_range: SubRange,
        dst_range: SubRange,
        tl_opt: Option<u16>,
    ) -> (r: Result<Ticket, MonitorError>)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).identity_preserved(old(self)),
            final(self).arena_count_spec() == old(self).arena_count_spec(),
            final(self).tier_count_spec() == old(self).tier_count_spec(),
            final(self).slots_locs_unchanged(old(self)),
            final(self).pin_shares_monotone(old(self)),
            final(self).ro_slabs_unchanged(old(self)),
            final(self).mws_spec() == old(self).mws_spec(),
            final(self).fences_spec() == old(self).fences_spec(),
            final(self).pulls_spec() == old(self).pulls_spec(),
            timelines_monotone(&old(self).timelines_spec(), &final(self).timelines_spec()),
            final(self).ledger_spec().extends(old(self).ledger_spec()),
            match r {
                Err(_) => true,
                Ok(wt) => (tl_opt is None ==> wt == Ticket::NONE) && (tl_opt matches Some(tl) ==> wt
                    != Ticket::NONE && wt.timeline == tl
                    && final(self).timelines_spec().valid_ticket(wt)),
            },
    {
        let source_g = match tl_opt {
            None => Ghost(EventSourceKind::host().source(0)),
            Some(tl) => match self.timelines.kind(tl) {
                Some(k) => Ghost(k.event_source(tl)),
                None => {
                    proof {
                        self.lemma_unchanged_except_preserves_locs_and_pins_refl();
                    }
                    return Err(MonitorError::InvalidTimeline);
                },
            },
        };
        let ghost t0 = self.timelines;
        let ghost l0 = self.ledger@;
        let Tracked(unused_ev) = self.take_fresh_event(source_g);
        let wt = match self.slots.submit_mut_to_mut_copy(
            src,
            dst,
            src_range,
            dst_range,
            tl_opt,
            &mut self.timelines,
            Tracked(self.instance.borrow()),
            Tracked(unused_ev),
            Tracked(self.ledger.borrow_mut()),
            Ghost(self.versions@.instance_id()),
            Ghost(self.node_id),
        ) {
            Ok(k) => k,
            Err(e) => {
                proof {
                    self.lemma_unchanged_except_preserves_locs_and_pins_refl();
                }
                return Err(e);
            },
        };
        proof {
            old(self).slots.lemma_slot_well_formed_at(
                dst.slot_spec(),
                self.instance@.id(),
                self.versions@.instance_id(),
                self.node_id,
                &t0,
                &l0,
            );
            self.post_write_preserve_tables(
                old(self),
                &t0,
                &l0,
                dst.slot_spec(),
                Some(src.slot_spec()),
            );
        }
        Ok(wt)
    }

    proof fn lemma_unchanged_except_preserves_locs_and_pins_refl(&self)
        requires
            self.well_formed(),
        ensures
            self.slots_locs_unchanged(self),
            self.pin_shares_monotone(self),
    {
        broadcast use vstd::set::group_set_lemmas;

    }

    proof fn post_write_preserve_ro(
        ro_slabs: &RoSlabTable,
        l0: &KnowledgeLedger,
        l1: &KnowledgeLedger,
        id: InstanceId,
        node_id: NodeId,
        wloc: SlotLoc,
    )
        requires
            l0.valid(id, node_id),
            l1.extends(*l0),
            ro_slabs.well_formed(id, node_id, l0),
            forall|sl: SlabId|
                ro_slabs.valid_slab_id(sl) ==> #[trigger] ro_slabs.slab_loc_spec(sl) != wloc,
            forall|e: TransferEvent| #[trigger]
                l1.submitted.dom().contains(e) && !l0.submitted.dom().contains(e)
                    ==> l1.submitted.map()[e].access.writes == ISet::empty().insert(wloc),
        ensures
            ro_slabs.well_formed(id, node_id, l1),
    {
        assert forall|sl: SlabId, e: TransferEvent|
            ro_slabs.valid_slab_id(sl) && #[trigger] l1.submitted.dom().contains(e)
                && !l0.submitted.dom().contains(
                e,
            ) implies !l1.submitted.map()[e].access.writes.contains(
            #[trigger] ro_slabs.slab_loc_spec(sl),
        ) by {
            broadcast use vstd::iset::group_iset_lemmas;

            assert(ro_slabs.slab_loc_spec(sl) != wloc);
            assert(l1.submitted.map()[e].access.writes == ISet::empty().insert(wloc));
        }
        ro_slabs.lemma_preserve_disjoint_writes(id, node_id, l0, l1);
    }

    proof fn post_write_preserve_has_loc(slots_before: &SlotTable, slots_after: &SlotTable)
        requires
            slots_after.len_spec() == slots_before.len_spec(),
            forall|s: SlotId|
                slots_before.valid_slot_id(s) ==> #[trigger] slots_after.slot_loc_spec(s)
                    == slots_before.slot_loc_spec(s),
        ensures
            forall|l: SlotLoc| #[trigger] slots_after.has_loc(l) == slots_before.has_loc(l),
    {
        assert forall|l: SlotLoc| #[trigger] slots_after.has_loc(l) == slots_before.has_loc(l) by {
            if slots_after.has_loc(l) {
                let i = choose|i: u32|
                    (i as nat) < slots_after.len_spec() && #[trigger] slots_after.slot_loc_spec(
                        SlotId(i),
                    ) == l;
                assert(slots_before.slot_loc_spec(SlotId(i)) == l);
            }
            if slots_before.has_loc(l) {
                let i = choose|i: u32|
                    (i as nat) < slots_before.len_spec() && #[trigger] slots_before.slot_loc_spec(
                        SlotId(i),
                    ) == l;
                assert(slots_after.slot_loc_spec(SlotId(i)) == l);
            }
        }
    }

    proof fn post_write_preserve_cert_modes(
        modes_before: Seq<u8>,
        modes_after: Seq<u8>,
        slots_before: &SlotTable,
        slots_after: &SlotTable,
        l0: &KnowledgeLedger,
        l1: &KnowledgeLedger,
        node_id: NodeId,
        dst_sid: SlotId,
        src_opt: Option<SlotId>,
    )
        requires
            l1.extends(*l0),
            slots_after.len_spec() == slots_before.len_spec(),
            slots_after.len_spec() <= u32::MAX as nat,
            modes_before.len() == slots_before.len_spec(),
            modes_after.len() == slots_after.len_spec(),
            slots_after.valid_slot_id(dst_sid),
            forall|i: int|
                0 <= i < modes_before.len() ==> {
                    let sid = SlotId(i as u32);
                    let mode = #[trigger] modes_before[i];
                    slots_before.meta_spec(sid).state == STATE_SEALING ==> {
                        let pw = slots_before.ghost_spec(sid).pending_write.unwrap();
                        &&& (mode == CERT_ON_OBSERVE ==> pw.writer.source.succeeds_on_observe())
                        &&& (mode == CERT_SUCCEEDED ==> event_succeeded(*l0, node_id, pw.writer))
                    }
                },
            forall|i: int|
                0 <= i < modes_after.len() && i != dst_sid.0 as int ==> #[trigger] modes_after[i]
                    == modes_before[i],
            slots_after.meta_spec(dst_sid).state == STATE_SEALING ==> {
                let pw = slots_after.ghost_spec(dst_sid).pending_write.unwrap();
                let mode = modes_after[dst_sid.0 as int];
                &&& (mode == CERT_ON_OBSERVE ==> pw.writer.source.succeeds_on_observe())
                &&& (mode == CERT_SUCCEEDED ==> event_succeeded(*l1, node_id, pw.writer))
            },
            match src_opt {
                None => forall|s: SlotId|
                    #![trigger slots_after.meta_spec(s)]
                    #![trigger slots_after.ghost_spec(s)]
                    #![trigger slots_before.meta_spec(s)]
                    #![trigger slots_before.ghost_spec(s)]
                    slots_after.valid_slot_id(s) && s != dst_sid ==> slots_after.meta_spec(s)
                        == slots_before.meta_spec(s) && slots_after.ghost_spec(s)
                        == slots_before.ghost_spec(s),
                Some(src_sid) => {
                    &&& src_sid != dst_sid
                    &&& slots_after.valid_slot_id(src_sid)
                    &&& slots_after.catalog_fields_unchanged_at(slots_before, src_sid)
                    &&& slots_after.ghost_spec(src_sid).pending_write == slots_before.ghost_spec(
                        src_sid,
                    ).pending_write
                    &&& forall|s: SlotId|
                        #![trigger slots_after.meta_spec(s)]
                        #![trigger slots_after.ghost_spec(s)]
                        #![trigger slots_before.meta_spec(s)]
                        #![trigger slots_before.ghost_spec(s)]
                        slots_after.valid_slot_id(s) && s != dst_sid && s != src_sid
                            ==> slots_after.meta_spec(s) == slots_before.meta_spec(s)
                            && slots_after.ghost_spec(s) == slots_before.ghost_spec(s)
                },
            },
        ensures
            forall|i: int|
                0 <= i < modes_after.len() ==> {
                    let sid = SlotId(i as u32);
                    let mode = #[trigger] modes_after[i];
                    slots_after.meta_spec(sid).state == STATE_SEALING ==> {
                        let pw = slots_after.ghost_spec(sid).pending_write.unwrap();
                        &&& (mode == CERT_ON_OBSERVE ==> pw.writer.source.succeeds_on_observe())
                        &&& (mode == CERT_SUCCEEDED ==> event_succeeded(*l1, node_id, pw.writer))
                    }
                },
    {
        KnowledgeLedger::lemma_extends_citations(*l0, *l1, node_id);
        assert forall|i: int| 0 <= i < modes_after.len() implies {
            let sid = SlotId(i as u32);
            let mode = #[trigger] modes_after[i];
            slots_after.meta_spec(sid).state == STATE_SEALING ==> {
                let pw = slots_after.ghost_spec(sid).pending_write.unwrap();
                &&& (mode == CERT_ON_OBSERVE ==> pw.writer.source.succeeds_on_observe())
                &&& (mode == CERT_SUCCEEDED ==> event_succeeded(*l1, node_id, pw.writer))
            }
        } by {
            let sid = SlotId(i as u32);
            if i == dst_sid.0 as int {
                assert(sid == dst_sid);
            } else {
                assert(sid != dst_sid);
                let bmode = modes_before[i];
                assert(modes_after[i] == bmode);
                if slots_after.meta_spec(sid).state == STATE_SEALING {
                    assert(slots_before.meta_spec(sid).state == STATE_SEALING);
                    assert(slots_after.ghost_spec(sid).pending_write == slots_before.ghost_spec(
                        sid,
                    ).pending_write);
                }
            }
        }
    }

    proof fn post_write_preserve_ro_disjoint_wloc(
        ro_slabs: &RoSlabTable,
        slots_before: &SlotTable,
        dst_sid: SlotId,
    )
        requires
            slots_before.valid_slot_id(dst_sid),
            forall|sl: SlabId|
                ro_slabs.valid_slab_id(sl) ==> !slots_before.has_loc(
                    #[trigger] ro_slabs.slab_loc_spec(sl),
                ),
        ensures
            forall|sl: SlabId|
                ro_slabs.valid_slab_id(sl) ==> #[trigger] ro_slabs.slab_loc_spec(sl)
                    != slots_before.slot_loc_spec(dst_sid),
    {
        let wloc = slots_before.slot_loc_spec(dst_sid);
        let wi = dst_sid.0;
        assert((wi as nat) < slots_before.len_spec() && slots_before.slot_loc_spec(SlotId(wi))
            == wloc);
        assert(slots_before.has_loc(wloc));
    }

    proof fn post_write_preserve_catalog_and_mws(
        catalog: &Catalog,
        mws: &MwTable,
        slots_before: &SlotTable,
        slots_after: &SlotTable,
        dst_sid: SlotId,
        src_opt: Option<SlotId>,
    )
        requires
            catalog.matches_slots(slots_before),
            forall|m: MwId|
                #![trigger mws.entry_spec(m)]
                #![trigger mws.ghost_spec(m)]
                mws.valid_mw_id(m) ==> {
                    let e = mws.entry_spec(m);
                    let g = mws.ghost_spec(m);
                    e.state != MwState::Free ==> {
                        &&& slots_before.valid_slot_id(e.slot)
                        &&& g.fence_right matches Some(fr) && g.share == Some(fr.share())
                            && fr.loc() == slots_before.slot_loc_spec(e.slot)
                            && slots_before.ghost_spec(e.slot).active_fenced_shares.contains(
                            fr.share(),
                        )
                    }
                },
            slots_after.len_spec() == slots_before.len_spec(),
            slots_after.valid_slot_id(dst_sid),
            slots_before.meta_spec(dst_sid).state == STATE_MUTABLE,
            slots_after.meta_spec(dst_sid).state != STATE_PUBLISHED,
            slots_after.slot_ref_spec(dst_sid) == slots_before.slot_ref_spec(dst_sid),
            slots_after.ghost_spec(dst_sid).active_fenced_shares == slots_before.ghost_spec(
                dst_sid,
            ).active_fenced_shares,
            match src_opt {
                None => forall|s: SlotId|
                    #![trigger slots_after.meta_spec(s)]
                    #![trigger slots_after.ghost_spec(s)]
                    #![trigger slots_before.meta_spec(s)]
                    #![trigger slots_before.ghost_spec(s)]
                    slots_after.valid_slot_id(s) && s != dst_sid ==> slots_after.meta_spec(s)
                        == slots_before.meta_spec(s) && slots_after.ghost_spec(s)
                        == slots_before.ghost_spec(s),
                Some(src_sid) => {
                    &&& src_sid != dst_sid
                    &&& slots_after.valid_slot_id(src_sid)
                    &&& slots_after.shares_unchanged_at(slots_before, src_sid)
                    &&& slots_after.catalog_fields_unchanged_at(slots_before, src_sid)
                    &&& slots_after.slot_ref_spec(src_sid) == slots_before.slot_ref_spec(src_sid)
                    &&& forall|s: SlotId|
                        #![trigger slots_after.meta_spec(s)]
                        #![trigger slots_after.ghost_spec(s)]
                        #![trigger slots_before.meta_spec(s)]
                        #![trigger slots_before.ghost_spec(s)]
                        slots_after.valid_slot_id(s) && s != dst_sid && s != src_sid
                            ==> slots_after.meta_spec(s) == slots_before.meta_spec(s)
                            && slots_after.ghost_spec(s) == slots_before.ghost_spec(s)
                },
            },
        ensures
            catalog.matches_slots(slots_after),
            forall|m: MwId|
                #![trigger mws.entry_spec(m)]
                #![trigger mws.ghost_spec(m)]
                mws.valid_mw_id(m) ==> {
                    let e = mws.entry_spec(m);
                    let g = mws.ghost_spec(m);
                    e.state != MwState::Free ==> {
                        &&& slots_after.valid_slot_id(e.slot)
                        &&& g.fence_right matches Some(fr) && g.share == Some(fr.share())
                            && fr.loc() == slots_after.slot_loc_spec(e.slot)
                            && slots_after.ghost_spec(e.slot).active_fenced_shares.contains(
                            fr.share(),
                        )
                    }
                },
    {
        assert(catalog.matches_slots(slots_after));
    }

    proof fn post_write_preserve_pin_monotone(
        slots_before: &SlotTable,
        slots_after: &SlotTable,
        dst_sid: SlotId,
        src_opt: Option<SlotId>,
    )
        requires
            slots_after.len_spec() == slots_before.len_spec(),
            slots_after.valid_slot_id(dst_sid),
            slots_before.ghost_spec(dst_sid).active_pin_shares.len() == 0,
            slots_after.slot_ref_spec(dst_sid) == slots_before.slot_ref_spec(dst_sid),
            match src_opt {
                None => forall|s: SlotId|
                    #![trigger slots_after.meta_spec(s)]
                    #![trigger slots_after.ghost_spec(s)]
                    #![trigger slots_before.meta_spec(s)]
                    #![trigger slots_before.ghost_spec(s)]
                    slots_after.valid_slot_id(s) && s != dst_sid ==> slots_after.meta_spec(s)
                        == slots_before.meta_spec(s) && slots_after.ghost_spec(s)
                        == slots_before.ghost_spec(s),
                Some(src_sid) => {
                    &&& src_sid != dst_sid
                    &&& slots_after.valid_slot_id(src_sid)
                    &&& slots_after.shares_unchanged_at(slots_before, src_sid)
                    &&& slots_after.meta_spec(src_sid).generation == slots_before.meta_spec(
                        src_sid,
                    ).generation
                    &&& slots_after.slot_ref_spec(src_sid) == slots_before.slot_ref_spec(src_sid)
                    &&& forall|s: SlotId|
                        #![trigger slots_after.meta_spec(s)]
                        #![trigger slots_after.ghost_spec(s)]
                        #![trigger slots_before.meta_spec(s)]
                        #![trigger slots_before.ghost_spec(s)]
                        slots_after.valid_slot_id(s) && s != dst_sid && s != src_sid
                            ==> slots_after.meta_spec(s) == slots_before.meta_spec(s)
                            && slots_after.ghost_spec(s) == slots_before.ghost_spec(s)
                },
            },
        ensures
            forall|s: SlotId|
                slots_before.valid_slot_id(s) ==> {
                    &&& #[trigger] slots_after.slot_loc_spec(s) == slots_before.slot_loc_spec(s)
                    &&& (slots_before.ghost_spec(s).active_pin_shares.len() > 0 ==> (
                    slots_after.meta_spec(s).generation == slots_before.meta_spec(s).generation
                        && slots_before.ghost_spec(s).active_pin_shares.subset_of(
                        slots_after.ghost_spec(s).active_pin_shares,
                    )))
                },
    {
        broadcast use vstd::set::group_set_lemmas;

    }

    proof fn post_write_preserve_tables(
        &self,
        before: &Self,
        t0: &TimelineTable,
        l0: &KnowledgeLedger,
        dst_sid: SlotId,
        src_opt: Option<SlotId>,
    )
        requires
            before.well_formed(),
            *t0 == before.timelines,
            *l0 == before.ledger@,
            self.node_id == before.node_id,
            self.arenas == before.arenas,
            self.tiers == before.tiers,
            self.next_version == before.next_version,
            self.version_limit == before.version_limit,
            self.catalog == before.catalog,
            self.ro_slabs == before.ro_slabs,
            self.mws == before.mws,
            self.pulls == before.pulls,
            self.fences == before.fences,
            self.instance == before.instance,
            self.versions == before.versions,
            self.events_fresh_ok(),
            self.shares_fresh_ok(),
            self.timelines.well_formed(self.instance@.id(), self.node_id, &self.ledger@),
            complete_receipts(self.ledger@),
            timelines_monotone(t0, &self.timelines),
            self.ledger@.extends(*l0),
            self.slots.well_formed(
                self.instance@.id(),
                self.versions@.instance_id(),
                self.node_id,
                &self.timelines,
                &self.ledger@,
            ),
            self.slots.len_spec() == before.slots.len_spec(),
            self.slots.valid_slot_id(dst_sid),
            before.slots.meta_spec(dst_sid).state == STATE_MUTABLE,
            before.slots.ghost_spec(dst_sid).active_pin_shares.len() == 0,
            before.slots.ghost_spec(dst_sid).active_fenced_shares.len() == 0,
            self.slots.slot_ref_spec(dst_sid) == before.slots.slot_ref_spec(dst_sid),
            self.slots.meta_spec(dst_sid).arena == before.slots.meta_spec(dst_sid).arena,
            self.slots.meta_spec(dst_sid).tier == before.slots.meta_spec(dst_sid).tier,
            self.slots.meta_spec(dst_sid).state != STATE_PUBLISHED,
            self.slots.ghost_spec(dst_sid).active_fenced_shares == before.slots.ghost_spec(
                dst_sid,
            ).active_fenced_shares,
            match src_opt {
                None => forall|s: SlotId|
                    #![trigger self.slots.meta_spec(s)]
                    #![trigger self.slots.ghost_spec(s)]
                    #![trigger before.slots.meta_spec(s)]
                    #![trigger before.slots.ghost_spec(s)]
                    self.slots.valid_slot_id(s) && s != dst_sid ==> self.slots.meta_spec(s)
                        == before.slots.meta_spec(s) && self.slots.ghost_spec(s)
                        == before.slots.ghost_spec(s),
                Some(src_sid) => {
                    &&& src_sid != dst_sid
                    &&& self.slots.valid_slot_id(src_sid)
                    &&& self.slots.shares_unchanged_at(&before.slots, src_sid)
                    &&& self.slots.catalog_fields_unchanged_at(&before.slots, src_sid)
                    &&& self.slots.meta_spec(src_sid).generation == before.slots.meta_spec(
                        src_sid,
                    ).generation
                    &&& self.slots.ghost_spec(src_sid).pending_write == before.slots.ghost_spec(
                        src_sid,
                    ).pending_write
                    &&& self.slots.slot_ref_spec(src_sid) == before.slots.slot_ref_spec(src_sid)
                    &&& forall|s: SlotId|
                        #![trigger self.slots.meta_spec(s)]
                        #![trigger self.slots.ghost_spec(s)]
                        #![trigger before.slots.meta_spec(s)]
                        #![trigger before.slots.ghost_spec(s)]
                        self.slots.valid_slot_id(s) && s != dst_sid && s != src_sid
                            ==> self.slots.meta_spec(s) == before.slots.meta_spec(s)
                            && self.slots.ghost_spec(s) == before.slots.ghost_spec(s)
                },
            },
            forall|e: TransferEvent| #[trigger]
                self.ledger@.submitted.dom().contains(e) && !l0.submitted.dom().contains(e)
                    ==> self.ledger@.submitted.map()[e].access.writes == ISet::empty().insert(
                    before.slots.slot_loc_spec(dst_sid),
                ),
            self.slot_cert_modes@.len() == self.slots.len_spec(),
            forall|i: int|
                0 <= i < self.slot_cert_modes@.len() && i != dst_sid.0 as int
                    ==> #[trigger] self.slot_cert_modes@[i] == before.slot_cert_modes@[i],
            self.slots.meta_spec(dst_sid).state == STATE_SEALING ==> {
                let pw = self.slots.ghost_spec(dst_sid).pending_write.unwrap();
                let mode = self.slot_cert_modes@[dst_sid.0 as int];
                &&& (mode == CERT_ON_OBSERVE ==> pw.writer.source.succeeds_on_observe())
                &&& (mode == CERT_SUCCEEDED ==> event_succeeded(
                    self.ledger@,
                    self.node_id,
                    pw.writer,
                ))
            },
        ensures
            self.well_formed(),
            self.slots_locs_unchanged(before),
            self.pin_shares_monotone(before),
    {
        let id = self.instance@.id();
        let ver_id = self.versions@.instance_id();
        self.timelines.lemma_well_formed_bounds(id, self.node_id, &self.ledger@);
        self.fences.lemma_preserve_timelines_monotone(t0, &self.timelines);
        self.mws.lemma_preserve_timelines_monotone(id, ver_id, self.node_id, t0, &self.timelines);
        self.pulls.lemma_preserve_timelines_monotone(ver_id, t0, &self.timelines);
        let wloc = before.slots.slot_loc_spec(dst_sid);
        Self::post_write_preserve_ro_disjoint_wloc(&self.ro_slabs, &before.slots, dst_sid);
        Self::post_write_preserve_ro(&self.ro_slabs, l0, &self.ledger@, id, self.node_id, wloc);
        Self::post_write_preserve_has_loc(&before.slots, &self.slots);
        self.slots.lemma_len_le_max(id, ver_id, self.node_id, &self.timelines, &self.ledger@);
        Self::post_write_preserve_cert_modes(
            before.slot_cert_modes@,
            self.slot_cert_modes@,
            &before.slots,
            &self.slots,
            l0,
            &self.ledger@,
            self.node_id,
            dst_sid,
            src_opt,
        );
        Self::post_write_preserve_catalog_and_mws(
            &self.catalog,
            &self.mws,
            &before.slots,
            &self.slots,
            dst_sid,
            src_opt,
        );
        Self::post_write_preserve_pin_monotone(&before.slots, &self.slots, dst_sid, src_opt);
    }

    pub fn publish_slot(&mut self, slot: SlotId) -> (r: Result<VersionId, MonitorError>)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).identity_preserved(old(self)),
            final(self).arena_count_spec() == old(self).arena_count_spec(),
            final(self).tier_count_spec() == old(self).tier_count_spec(),
            final(self).slots_locs_unchanged(old(self)),
            final(self).pin_shares_monotone(old(self)),
            final(self).ro_slabs_unchanged(old(self)),
            final(self).timelines_spec() == old(self).timelines_spec(),
            final(self).mws_spec() == old(self).mws_spec(),
            final(self).fences_spec() == old(self).fences_spec(),
            final(self).pulls_spec() == old(self).pulls_spec(),
            final(self).ledger_spec() == old(self).ledger_spec(),
            match r {
                Err(_) => *final(self) == *old(self),
                Ok(ver) => final(self).slots_spec().valid_slot_id(slot)
                    && final(self).slots_spec().meta_spec(slot).state == STATE_PUBLISHED
                    && final(self).slots_spec().meta_spec(slot).version == ver,
            },
    {
        proof {
            self.timelines.lemma_well_formed_bounds(
                self.instance@.id(),
                self.node_id,
                &self.ledger@,
            );
            self.lemma_unchanged_except_preserves_locs_and_pins_refl();
        }
        let meta = match self.slots.slot_meta(slot) {
            Ok(m) => m,
            Err(e) => return Err(e),
        };
        if meta.state != STATE_SEALING {
            return Err(MonitorError::InvalidState);
        }
        if !self.timelines.is_retired(meta.last_write_ticket) {
            return Err(MonitorError::WouldConflict);
        }
        let idx = slot.0 as usize;
        let mode = self.slot_cert_modes[idx];
        if mode != CERT_ON_OBSERVE && mode != CERT_SUCCEEDED {
            return Err(MonitorError::WouldConflict);
        }
        if self.next_version > self.version_limit {
            return Err(MonitorError::SequenceExhausted);
        }
        if self.catalog.lookup_scoped(meta.key, meta.tier).is_some() {
            return Err(MonitorError::AlreadyExists);
        }
        if self.catalog.used_frames(meta.key.tenant, meta.key.arena, meta.tier) == u32::MAX {
            return Err(MonitorError::CapacityExhausted);
        }
        proof {
            self.slots.lemma_slot_well_formed_at(
                slot,
                self.instance@.id(),
                self.versions@.instance_id(),
                self.node_id,
                &self.timelines,
                &self.ledger@,
            );
            let pw = self.slots.ghost_spec(slot).pending_write.unwrap();
            if mode == CERT_ON_OBSERVE {
                if meta.last_write_ticket != Ticket::NONE {
                    self.timelines.lemma_confirmed_implies_knows(
                        self.instance@.id(),
                        self.node_id,
                        &self.ledger@,
                        meta.last_write_ticket.timeline,
                        meta.last_write_ticket.seq,
                    );
                }
                assert(self.ledger@.citations(self.node_id).contains(pw.writer));
                assert(event_succeeded(self.ledger@, self.node_id, pw.writer));
            }
        }
        let ver = VersionId(self.next_version);
        let (k, tier, published_ver) = match self.slots.publish_slot(
            slot,
            ver,
            &self.timelines,
            Tracked(self.versions.borrow_mut()),
            Ghost(self.instance@.id()),
            Ghost(self.node_id),
            Tracked(self.ledger.borrow()),
        ) {
            Ok(res) => res,
            Err(e) => return Err(e),
        };
        match self.catalog.insert(k, tier, slot) {
            Ok(()) => {},
            Err(e) => {
                proof {
                    assert(false);
                }
                return Err(e);
            },
        }
        self.slot_cert_modes.set(idx, CERT_UNCONFIRMED);
        self.next_version = self.next_version + 1;
        proof {
            self.lemma_unchanged_except_preserves_locs_and_pins(old(self), slot, true);
        }
        Ok(published_ver)
    }

    pub fn pin(&mut self, key: ScopedKey, tier: TierId) -> (r: Result<PinTicket, MonitorError>)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).identity_preserved(old(self)),
            final(self).arena_count_spec() == old(self).arena_count_spec(),
            final(self).tier_count_spec() == old(self).tier_count_spec(),
            final(self).slots_locs_unchanged(old(self)),
            final(self).pin_shares_monotone(old(self)),
            final(self).ro_slabs_unchanged(old(self)),
            final(self).timelines_spec() == old(self).timelines_spec(),
            final(self).mws_spec() == old(self).mws_spec(),
            final(self).fences_spec() == old(self).fences_spec(),
            final(self).pulls_spec() == old(self).pulls_spec(),
            final(self).ledger_spec() == old(self).ledger_spec(),
            match r {
                Err(_) => true,
                Ok(pin) => {
                    let sid = pin.slot_spec();
                    &&& final(self).valid_pin(&pin)
                    &&& final(self).slots_spec().valid_slot_id(sid)
                    &&& final(self).slots_spec().meta_spec(sid).state == STATE_PUBLISHED
                    &&& final(self).slots_spec().meta_spec(sid).tenant == key.tenant
                    &&& final(self).slots_spec().meta_spec(sid).key == key
                    &&& final(self).slots_spec().meta_spec(sid).tier == tier
                },
            },
    {
        let sid = match self.catalog.lookup_scoped(key, tier) {
            Some(s) => s,
            None => {
                proof {
                    self.lemma_unchanged_except_preserves_locs_and_pins_refl();
                }
                return Err(MonitorError::NotFound);
            },
        };
        let Tracked(fresh) = self.take_fresh_share();
        let pin = match self.slots.pin_slot(
            sid,
            Tracked(self.instance.borrow()),
            Tracked(fresh),
            Ghost(self.versions@.instance_id()),
            Ghost(self.node_id),
            Ghost(&self.timelines),
            Tracked(self.ledger.borrow()),
        ) {
            Ok(p) => p,
            Err(e) => {
                proof {
                    self.lemma_unchanged_except_preserves_locs_and_pins_refl();
                }
                return Err(e);
            },
        };
        proof {
            self.lemma_unchanged_except_preserves_locs_and_pins(old(self), sid, true);
        }
        Ok(pin)
    }

    pub fn release_pin(&mut self, ticket: PinTicket) -> (r: Result<(), MonitorError>)
        requires
            old(self).well_formed(),
            old(self).valid_pin(&ticket),
        ensures
            final(self).well_formed(),
            final(self).identity_preserved(old(self)),
            final(self).arena_count_spec() == old(self).arena_count_spec(),
            final(self).tier_count_spec() == old(self).tier_count_spec(),
            final(self).slots_locs_unchanged(old(self)),
            final(self).ro_slabs_unchanged(old(self)),
            final(self).timelines_spec() == old(self).timelines_spec(),
            final(self).mws_spec() == old(self).mws_spec(),
            final(self).fences_spec() == old(self).fences_spec(),
            final(self).pulls_spec() == old(self).pulls_spec(),
            final(self).ledger_spec() == old(self).ledger_spec(),
            final(self).slots_spec().unchanged_except(&old(self).slots_spec(), ticket.slot_spec()),
            final(self).slots_spec().meta_spec(ticket.slot_spec()).generation == old(
                self,
            ).slots_spec().meta_spec(ticket.slot_spec()).generation,
            final(self).slots_spec().ghost_spec(ticket.slot_spec()).active_pin_shares == old(
                self,
            ).slots_spec().ghost_spec(ticket.slot_spec()).active_pin_shares.remove(
                ticket.lease_spec().share(),
            ),
            r is Ok,
    {
        let sid = ticket.slot();
        let res = self.slots.release_pin(
            ticket,
            Tracked(self.instance.borrow()),
            Ghost(self.versions@.instance_id()),
            Ghost(self.node_id),
            Ghost(&self.timelines),
            Tracked(self.ledger.borrow()),
        );
        proof {
            Self::post_write_preserve_has_loc(&old(self).slots, &self.slots);
        }
        res
    }

    proof fn lemma_pin_shares_monotone_trans(m0: &Self, m1: &Self, m2: &Self)
        requires
            m1.pin_shares_monotone(m0),
            m2.pin_shares_monotone(m1),
        ensures
            m2.pin_shares_monotone(m0),
    {
        broadcast use vstd::set::group_set_lemmas;

        assert forall|s: SlotId|
            m0.slots_spec().valid_slot_id(s) implies #[trigger] m2.slots_spec().slot_loc_spec(s)
            == m0.slots_spec().slot_loc_spec(s) && (m0.slots_spec().ghost_spec(
            s,
        ).active_pin_shares.len() > 0 ==> (m2.slots_spec().meta_spec(s).generation
            == m0.slots_spec().meta_spec(s).generation && m0.slots_spec().ghost_spec(
            s,
        ).active_pin_shares.subset_of(m2.slots_spec().ghost_spec(s).active_pin_shares))) by {
            assert(m1.slots_spec().slot_loc_spec(s) == m0.slots_spec().slot_loc_spec(s));
            assert(m2.slots_spec().slot_loc_spec(s) == m1.slots_spec().slot_loc_spec(s));
            if m0.slots_spec().ghost_spec(s).active_pin_shares.len() > 0 {
                let sh = m0.slots_spec().ghost_spec(s).active_pin_shares.choose();
                assert(m1.slots_spec().ghost_spec(s).active_pin_shares.contains(sh));
                assert(m1.slots_spec().ghost_spec(s).active_pin_shares.len() > 0);
            }
        }
    }

    proof fn lemma_evict_catalog_matches(
        cat_before: &Catalog,
        cat_after: &Catalog,
        slots_before: &SlotTable,
        slots_after: &SlotTable,
        key: ScopedKey,
        tier: TierId,
        sid: SlotId,
    )
        requires
            cat_before.matches_slots(slots_before),
            ({
                let ck = CatalogKey { scoped: key, tier };
                cat_before.view().contains_key(ck) && cat_before.view()[ck] == sid
                    && cat_after.view() == cat_before.view().remove(ck)
            }),
            slots_after.unchanged_except(slots_before, sid),
            slots_after.meta_spec(sid).state == STATE_DRAINING,
        ensures
            cat_after.matches_slots(slots_after),
    {
        broadcast use vstd::map::group_map_lemmas;

        assert(cat_after.matches_slots(slots_after));
    }

    /// Consume `MutTicket` and transition `Mutable -> Draining`. When `tl_opt` is `Some(tl)`,
    /// submits a write barrier on `tl` first so reclamation waits for `tl` to drain.
    pub fn free_mut(&mut self, ticket: MutTicket, tl_opt: Option<u16>) -> (r: Result<
        Ticket,
        MonitorError,
    >)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).identity_preserved(old(self)),
            final(self).arena_count_spec() == old(self).arena_count_spec(),
            final(self).tier_count_spec() == old(self).tier_count_spec(),
            final(self).slots_locs_unchanged(old(self)),
            final(self).pin_shares_monotone(old(self)),
            final(self).ro_slabs_unchanged(old(self)),
            final(self).mws_spec() == old(self).mws_spec(),
            final(self).fences_spec() == old(self).fences_spec(),
            final(self).pulls_spec() == old(self).pulls_spec(),
            timelines_monotone(&old(self).timelines_spec(), &final(self).timelines_spec()),
            final(self).ledger_spec().extends(old(self).ledger_spec()),
            match r {
                Err(_) => true,
                Ok(wt) => final(self).slots_spec().valid_slot_id(ticket.slot_spec())
                    && final(self).slots_spec().meta_spec(ticket.slot_spec()).state
                    == STATE_DRAINING && (tl_opt is None ==> wt == Ticket::NONE) && (
                tl_opt matches Some(tl) ==> wt != Ticket::NONE && wt.timeline == tl
                    && final(self).timelines_spec().valid_ticket(wt)),
            },
    {
        let wt = match tl_opt {
            Some(tl) => match self.submit_mut_write(&ticket, Some(tl)) {
                Ok(k) => k,
                Err(e) => return Err(e),
            },
            None => {
                proof {
                    self.lemma_unchanged_except_preserves_locs_and_pins_refl();
                }
                Ticket::NONE
            },
        };
        let ghost mid = *self;
        let sid = ticket.slot();
        if let Err(e) = self.slots.free_mut(
            ticket,
            None,
            &self.timelines,
            Ghost(self.instance@.id()),
            Ghost(self.versions@.instance_id()),
            Ghost(self.node_id),
            Tracked(self.ledger.borrow()),
        ) {
            return Err(e);
        }
        proof {
            mid.slots.lemma_no_pins_when_unpinned(
                sid,
                self.instance@.id(),
                self.versions@.instance_id(),
                self.node_id,
                &self.timelines,
                &self.ledger@,
            );
            self.lemma_unchanged_except_preserves_locs_and_pins(&mid, sid, false);
            Self::lemma_pin_shares_monotone_trans(old(self), &mid, self);
        }
        Ok(wt)
    }

    pub fn record_read(&mut self, ticket: &PinTicket, read_ticket: Ticket) -> (r: Result<
        (),
        MonitorError,
    >)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).identity_preserved(old(self)),
            final(self).arena_count_spec() == old(self).arena_count_spec(),
            final(self).tier_count_spec() == old(self).tier_count_spec(),
            final(self).slots_locs_unchanged(old(self)),
            final(self).pin_shares_monotone(old(self)),
            final(self).ro_slabs_unchanged(old(self)),
            final(self).timelines_spec() == old(self).timelines_spec(),
            final(self).mws_spec() == old(self).mws_spec(),
            final(self).fences_spec() == old(self).fences_spec(),
            final(self).pulls_spec() == old(self).pulls_spec(),
            final(self).ledger_spec() == old(self).ledger_spec(),
    {
        if let Err(e) = self.slots.record_read(
            ticket,
            read_ticket,
            &self.timelines,
            Ghost(self.instance@.id()),
            Ghost(self.versions@.instance_id()),
            Ghost(self.node_id),
            Tracked(self.ledger.borrow()),
        ) {
            proof {
                self.lemma_unchanged_except_preserves_locs_and_pins_refl();
            }
            return Err(e);
        }
        proof {
            self.lemma_unchanged_except_preserves_locs_and_pins(
                old(self),
                ticket.slot_spec(),
                true,
            );
        }
        Ok(())
    }

    pub fn evict(&mut self, key: ScopedKey, tier: TierId, unlink_if_pinned: bool) -> (r: Result<
        SlotId,
        MonitorError,
    >)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).identity_preserved(old(self)),
            final(self).arena_count_spec() == old(self).arena_count_spec(),
            final(self).tier_count_spec() == old(self).tier_count_spec(),
            final(self).slots_locs_unchanged(old(self)),
            final(self).pin_shares_monotone(old(self)),
            final(self).ro_slabs_unchanged(old(self)),
            final(self).timelines_spec() == old(self).timelines_spec(),
            final(self).mws_spec() == old(self).mws_spec(),
            final(self).fences_spec() == old(self).fences_spec(),
            final(self).pulls_spec() == old(self).pulls_spec(),
            final(self).ledger_spec() == old(self).ledger_spec(),
            match r {
                Err(_) => *final(self) == *old(self),
                Ok(sid) => final(self).slots_spec().valid_slot_id(sid)
                    && !final(self).catalog_spec().view().contains_key(
                    CatalogKey { scoped: key, tier },
                ) && final(self).slots_spec().meta_spec(sid).state == STATE_DRAINING,
            },
    {
        proof {
            self.lemma_unchanged_except_preserves_locs_and_pins_refl();
        }
        let sid = match self.catalog.lookup_scoped(key, tier) {
            Some(s) => s,
            None => return Err(MonitorError::NotFound),
        };
        if let Err(e) = self.slots.mark_draining(
            sid,
            unlink_if_pinned,
            Ghost(self.instance@.id()),
            Ghost(self.versions@.instance_id()),
            Ghost(self.node_id),
            Ghost(&self.timelines),
            Tracked(self.ledger.borrow()),
        ) {
            return Err(e);
        }
        let rem = self.catalog.remove(key, tier);
        proof {
            assert(rem is Ok);
            Self::lemma_evict_catalog_matches(
                &old(self).catalog,
                &self.catalog,
                &old(self).slots,
                &self.slots,
                key,
                tier,
                sid,
            );
            self.lemma_unchanged_except_preserves_locs_and_pins(old(self), sid, true);
        }
        Ok(sid)
    }

    pub fn reclaim_slot(&mut self, slot: SlotId) -> (r: Result<(), MonitorError>)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).identity_preserved(old(self)),
            final(self).arena_count_spec() == old(self).arena_count_spec(),
            final(self).tier_count_spec() == old(self).tier_count_spec(),
            final(self).slots_locs_unchanged(old(self)),
            final(self).pin_shares_monotone(old(self)),
            final(self).ro_slabs_unchanged(old(self)),
            final(self).timelines_spec() == old(self).timelines_spec(),
            final(self).mws_spec() == old(self).mws_spec(),
            final(self).fences_spec() == old(self).fences_spec(),
            final(self).pulls_spec() == old(self).pulls_spec(),
            final(self).ledger_spec() == old(self).ledger_spec(),
            match r {
                Err(_) => *final(self) == *old(self),
                Ok(()) => final(self).slots_spec().valid_slot_id(slot)
                    && final(self).slots_spec().meta_spec(slot).state == STATE_EMPTY,
            },
    {
        proof {
            self.lemma_unchanged_except_preserves_locs_and_pins_refl();
        }
        if let Err(e) = self.slots.reclaim_slot(
            slot,
            &self.timelines,
            Ghost(self.instance@.id()),
            Ghost(self.versions@.instance_id()),
            Ghost(self.node_id),
            Tracked(self.ledger.borrow()),
        ) {
            return Err(e);
        }
        proof {
            old(self).slots.lemma_no_pins_when_unpinned(
                slot,
                self.instance@.id(),
                self.versions@.instance_id(),
                self.node_id,
                &self.timelines,
                &self.ledger@,
            );
            self.lemma_unchanged_except_preserves_locs_and_pins(old(self), slot, false);
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Copy & Gather Grants
    // -----------------------------------------------------------------------
    pub fn copy_slot_grant(
        &self,
        src: &PinTicket,
        dst: &MutTicket,
        src_range: SubRange,
        dst_range: SubRange,
    ) -> (r: Result<CopyGrant, MonitorError>)
        requires
            self.well_formed(),
        ensures
            r matches Ok(g) ==> {
                &&& g.src_slot == src.slot_spec()
                &&& g.dst_slot == dst.slot_spec()
                &&& g.src_slot != g.dst_slot
                &&& g.src_range.byte_len == g.dst_range.byte_len
                &&& g.src_ref@.well_formed()
                &&& g.dst_ref@.well_formed()
                &&& g.src_ref@.loc != g.dst_ref@.loc
            },
    {
        if src.slot().0 == dst.slot().0 || src_range.byte_len != dst_range.byte_len {
            return Err(MonitorError::InvalidArgument);
        }
        let sm = match self.slots.slot_meta(src.slot()) {
            Ok(m) => m,
            Err(e) => return Err(e),
        };
        let dm = match self.slots.slot_meta(dst.slot()) {
            Ok(m) => m,
            Err(e) => return Err(e),
        };
        if sm.generation != src.generation() || sm.active_local_pins == 0 || (sm.state
            != STATE_PUBLISHED && sm.state != STATE_SEALING) {
            return Err(MonitorError::InvalidState);
        }
        if dm.generation != dst.generation() || dm.state != STATE_MUTABLE {
            return Err(MonitorError::InvalidState);
        }
        let s_cap = self.tiers[sm.tier.0 as usize].slot_bytes;
        let d_cap = self.tiers[dm.tier.0 as usize].slot_bytes;
        if !src_range.is_valid_for(s_cap) || !dst_range.is_valid_for(d_cap) {
            return Err(MonitorError::InvalidRange);
        }
        proof {
            self.slots.lemma_slot_well_formed_at(
                src.slot_spec(),
                self.instance@.id(),
                self.versions@.instance_id(),
                self.node_id,
                &self.timelines,
                &self.ledger@,
            );
            self.slots.lemma_slot_well_formed_at(
                dst.slot_spec(),
                self.instance@.id(),
                self.versions@.instance_id(),
                self.node_id,
                &self.timelines,
                &self.ledger@,
            );
            self.slots.lemma_distinct_slots_disjoint_locs(
                src.slot_spec(),
                dst.slot_spec(),
                self.instance@.id(),
                self.versions@.instance_id(),
                self.node_id,
                &self.timelines,
                &self.ledger@,
            );
        }
        let ghost sref = self.slots.slot_ref_spec(src.slot_spec()).sub_slice(
            src_range.byte_offset,
            src_range.byte_len,
        );
        let ghost dref = self.slots.slot_ref_spec(dst.slot_spec()).sub_slice(
            dst_range.byte_offset,
            dst_range.byte_len,
        );
        let ghost cert = self.slots.ghost_spec(src.slot_spec()).cert;
        Ok(
            CopyGrant {
                src_slot: src.slot(),
                dst_slot: dst.slot(),
                src_range,
                dst_range,
                src_write_ticket: sm.last_write_ticket,
                dst_write_ticket: dm.last_write_ticket,
                src_ref: Ghost(sref),
                dst_ref: Ghost(dref),
                source_cert: Ghost(cert),
            },
        )
    }

    pub fn copy_mut_to_mut_grant(
        &self,
        src: &MutTicket,
        dst: &MutTicket,
        src_range: SubRange,
        dst_range: SubRange,
    ) -> (r: Result<CopyGrant, MonitorError>)
        requires
            self.well_formed(),
        ensures
            r matches Ok(g) ==> {
                &&& g.src_slot == src.slot_spec()
                &&& g.dst_slot == dst.slot_spec()
                &&& g.src_slot != g.dst_slot
                &&& g.src_range.byte_len == g.dst_range.byte_len
                &&& g.src_ref@.well_formed()
                &&& g.dst_ref@.well_formed()
                &&& g.src_ref@.loc != g.dst_ref@.loc
            },
    {
        if src.slot().0 == dst.slot().0 || src_range.byte_len != dst_range.byte_len {
            return Err(MonitorError::InvalidArgument);
        }
        let sm = match self.slots.slot_meta(src.slot()) {
            Ok(m) => m,
            Err(e) => return Err(e),
        };
        let dm = match self.slots.slot_meta(dst.slot()) {
            Ok(m) => m,
            Err(e) => return Err(e),
        };
        if sm.generation != src.generation() || sm.state != STATE_MUTABLE || dm.generation
            != dst.generation() || dm.state != STATE_MUTABLE {
            return Err(MonitorError::InvalidState);
        }
        let s_cap = self.tiers[sm.tier.0 as usize].slot_bytes;
        let d_cap = self.tiers[dm.tier.0 as usize].slot_bytes;
        if !src_range.is_valid_for(s_cap) || !dst_range.is_valid_for(d_cap) {
            return Err(MonitorError::InvalidRange);
        }
        proof {
            self.slots.lemma_slot_well_formed_at(
                src.slot_spec(),
                self.instance@.id(),
                self.versions@.instance_id(),
                self.node_id,
                &self.timelines,
                &self.ledger@,
            );
            self.slots.lemma_slot_well_formed_at(
                dst.slot_spec(),
                self.instance@.id(),
                self.versions@.instance_id(),
                self.node_id,
                &self.timelines,
                &self.ledger@,
            );
            self.slots.lemma_distinct_slots_disjoint_locs(
                src.slot_spec(),
                dst.slot_spec(),
                self.instance@.id(),
                self.versions@.instance_id(),
                self.node_id,
                &self.timelines,
                &self.ledger@,
            );
        }
        let ghost sref = self.slots.slot_ref_spec(src.slot_spec()).sub_slice(
            src_range.byte_offset,
            src_range.byte_len,
        );
        let ghost dref = self.slots.slot_ref_spec(dst.slot_spec()).sub_slice(
            dst_range.byte_offset,
            dst_range.byte_len,
        );
        Ok(
            CopyGrant {
                src_slot: src.slot(),
                dst_slot: dst.slot(),
                src_range,
                dst_range,
                src_write_ticket: sm.last_write_ticket,
                dst_write_ticket: dm.last_write_ticket,
                src_ref: Ghost(sref),
                dst_ref: Ghost(dref),
                source_cert: Ghost(None),
            },
        )
    }

    pub fn gather_slab_to_host_grant(
        &self,
        slab_id: SlabId,
        row_ids: &[u32],
        dst_capacity_bytes: u64,
    ) -> (r: Result<GatherPlan, MonitorError>)
        requires
            self.well_formed(),
        ensures
            r matches Ok(plan) ==> {
                &&& self.ro_slabs_spec().valid_slab_id(slab_id)
                &&& plan.total_bytes <= dst_capacity_bytes
                &&& plan.total_bytes as nat == row_ids@.len() * (
                self.ro_slabs_spec().row_bytes_spec(slab_id) as nat)
                &&& forall|i: int|
                    0 <= i < row_ids@.len() ==> (row_ids@[i] as u64)
                        < self.ro_slabs_spec().num_rows_spec(slab_id)
            },
    {
        self.ro_slabs.validate_gather_to_host(
            slab_id,
            row_ids,
            dst_capacity_bytes,
            Ghost(self.instance@.id()),
            Ghost(self.node_id),
            Tracked(self.ledger.borrow()),
        )
    }

    // -----------------------------------------------------------------------
    // RDMA MW & Pull Grants
    // -----------------------------------------------------------------------
    fn validate_rdma_bind(&self, slot: SlotId, range: SubRange, bind_ticket: Ticket) -> (r: Result<
        SlotMeta,
        MonitorError,
    >)
        requires
            self.well_formed(),
        ensures
            match r {
                Err(_) => true,
                Ok(m) => {
                    &&& self.slots.valid_slot_id(slot)
                    &&& m == self.slots.meta_spec(slot)
                    &&& m.state == STATE_PUBLISHED
                    &&& self.timelines.bounds_ok()
                    &&& self.timelines.valid_ticket(bind_ticket)
                },
            },
    {
        proof {
            self.timelines.lemma_well_formed_bounds(
                self.instance@.id(),
                self.node_id,
                &self.ledger@,
            );
        }
        let m = match self.slots.slot_meta(slot) {
            Ok(meta) => meta,
            Err(e) => return Err(e),
        };
        if m.state != STATE_PUBLISHED {
            return Err(MonitorError::InvalidState);
        }
        let cap = self.tiers[m.tier.0 as usize].slot_bytes;
        if !range.is_valid_for(cap) {
            return Err(MonitorError::InvalidRange);
        }
        if !self.timelines.contains_ticket(bind_ticket) {
            return Err(MonitorError::InvalidTicket);
        }
        Ok(m)
    }

    pub fn rdma_bind_grant(
        &mut self,
        slot: SlotId,
        range: SubRange,
        peer_node: NodeId,
        rkey: u32,
        remote_addr: u64,
        bind_ticket: Ticket,
    ) -> (r: Result<(MwId, GrantCapFrame, Tracked<ShareLease>), MonitorError>)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).identity_preserved(old(self)),
            final(self).arena_count_spec() == old(self).arena_count_spec(),
            final(self).tier_count_spec() == old(self).tier_count_spec(),
            final(self).slots_locs_unchanged(old(self)),
            final(self).pin_shares_monotone(old(self)),
            final(self).ro_slabs_unchanged(old(self)),
            final(self).timelines_spec() == old(self).timelines_spec(),
            final(self).fences_spec() == old(self).fences_spec(),
            final(self).pulls_spec() == old(self).pulls_spec(),
            final(self).ledger_spec() == old(self).ledger_spec(),
            match r {
                Err(_) => final(self).mws_spec() == old(self).mws_spec(),
                Ok((mw_id, frame, lease)) => {
                    &&& final(self).mws_spec().unchanged_except(&old(self).mws_spec(), mw_id)
                    &&& final(self).mws_spec().valid_mw_id(mw_id)
                    &&& ((mw_id.0 as nat) < old(self).mws_spec().len_spec() ==> old(
                        self,
                    ).mws_spec().entry_spec(mw_id).state == MwState::Free)
                    &&& final(self).mws_spec().entry_spec(mw_id).state == MwState::Binding
                    &&& final(self).mws_spec().entry_spec(mw_id).slot == slot
                    &&& final(self).mws_spec().entry_spec(mw_id).grant_tag == frame.grant_tag
                    &&& frame.range == range
                    &&& final(self).valid_mw_lease(mw_id, &lease@)
                },
            },
    {
        proof {
            self.lemma_unchanged_except_preserves_locs_and_pins_refl();
        }
        let m = match self.validate_rdma_bind(slot, range, bind_ticket) {
            Ok(meta) => meta,
            Err(e) => return Err(e),
        };
        let Tracked(fresh) = self.take_fresh_share();
        let (Tracked(lease), Tracked(fright)) = match self.slots.acquire_fenced_share(
            slot,
            Tracked(self.instance.borrow()),
            Tracked(fresh),
            Ghost(self.versions@.instance_id()),
            Ghost(self.node_id),
            Ghost(&self.timelines),
            Tracked(self.ledger.borrow()),
        ) {
            Ok(pair) => pair,
            Err(e) => return Err(e),
        };
        proof {
            self.slots.lemma_published_has_cert(
                slot,
                self.instance@.id(),
                self.versions@.instance_id(),
                self.node_id,
                &self.timelines,
                &self.ledger@,
            );
        }
        let ghost cert = self.slots.ghost_spec(slot).cert.unwrap();
        let tracked vb = VersionLedger::duplicate_binding(
            self.slots.borrow_version_binding(
                slot,
                self.instance@.id(),
                self.versions@.instance_id(),
                self.node_id,
                &self.timelines,
                &self.ledger@,
            ),
        );
        let (mw_id, frame) = match self.mws.begin_bind(
            slot,
            m.generation,
            range,
            rkey,
            remote_addr,
            peer_node,
            m.version,
            bind_ticket,
            &self.timelines,
            Tracked(fright),
            Tracked(vb),
            Ghost(cert),
            Ghost(self.instance@.id()),
            Ghost(self.versions@.instance_id()),
            Ghost(self.node_id),
        ) {
            Ok(pair) => pair,
            Err(e) => {
                let _ = self.slots.release_fenced_share(
                    slot,
                    Tracked(self.instance.borrow()),
                    Tracked(lease),
                    Ghost(self.versions@.instance_id()),
                    Ghost(self.node_id),
                    Ghost(&self.timelines),
                    Tracked(self.ledger.borrow()),
                );
                proof {
                    self.lemma_unchanged_except_preserves_locs_and_pins(old(self), slot, true);
                }
                return Err(e);
            },
        };
        proof {
            self.lemma_unchanged_except_preserves_locs_and_pins(old(self), slot, true);
        }
        Ok((mw_id, frame, Tracked(lease)))
    }

    pub fn complete_rdma_bind(&mut self, mw_id: MwId) -> (r: Result<(), MonitorError>)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).identity_preserved(old(self)),
            final(self).arena_count_spec() == old(self).arena_count_spec(),
            final(self).tier_count_spec() == old(self).tier_count_spec(),
            final(self).slots_spec() == old(self).slots_spec(),
            final(self).ro_slabs_unchanged(old(self)),
            final(self).timelines_spec() == old(self).timelines_spec(),
            final(self).fences_spec() == old(self).fences_spec(),
            final(self).pulls_spec() == old(self).pulls_spec(),
            final(self).ledger_spec() == old(self).ledger_spec(),
            match r {
                Err(_) => *final(self) == *old(self),
                Ok(()) => final(self).mws_spec().unchanged_except(&old(self).mws_spec(), mw_id)
                    && final(self).mws_spec().entry_spec(mw_id).state == MwState::Bound
                    && final(self).mws_spec().entry_spec(mw_id).slot == old(
                    self,
                ).mws_spec().entry_spec(mw_id).slot && final(self).mws_spec().ghost_spec(mw_id)
                    == old(self).mws_spec().ghost_spec(mw_id),
            },
    {
        proof {
            self.timelines.lemma_well_formed_bounds(
                self.instance@.id(),
                self.node_id,
                &self.ledger@,
            );
        }
        self.mws.complete_bind(
            mw_id,
            &self.timelines,
            Ghost(self.instance@.id()),
            Ghost(self.versions@.instance_id()),
            Ghost(self.node_id),
        )
    }

    pub fn complete_rdma_release(
        &mut self,
        mw_id: MwId,
        frame: ReleaseCapFrame,
        Tracked(lease): Tracked<ShareLease>,
    ) -> (r: Result<(), MonitorError>)
        requires
            old(self).well_formed(),
            old(self).valid_mw_lease(mw_id, &lease),
        ensures
            final(self).well_formed(),
            final(self).identity_preserved(old(self)),
            final(self).arena_count_spec() == old(self).arena_count_spec(),
            final(self).tier_count_spec() == old(self).tier_count_spec(),
            final(self).slots_locs_unchanged(old(self)),
            final(self).pin_shares_monotone(old(self)),
            final(self).ro_slabs_unchanged(old(self)),
            final(self).timelines_spec() == old(self).timelines_spec(),
            final(self).fences_spec() == old(self).fences_spec(),
            final(self).pulls_spec() == old(self).pulls_spec(),
            final(self).ledger_spec() == old(self).ledger_spec(),
            match r {
                Err(_) => *final(self) == *old(self),
                Ok(()) => final(self).mws_spec().unchanged_except(&old(self).mws_spec(), mw_id)
                    && final(self).mws_spec().entry_spec(mw_id).state == MwState::Free,
            },
    {
        proof {
            self.lemma_unchanged_except_preserves_locs_and_pins_refl();
        }
        let sid = match self.mws.complete_cooperative_release(
            mw_id,
            frame,
            Ghost(self.instance@.id()),
            Ghost(self.versions@.instance_id()),
            Ghost(self.node_id),
            Ghost(&self.timelines),
        ) {
            Ok(s) => s,
            Err(e) => return Err(e),
        };
        let res = self.slots.release_fenced_share(
            sid,
            Tracked(self.instance.borrow()),
            Tracked(lease),
            Ghost(self.versions@.instance_id()),
            Ghost(self.node_id),
            Ghost(&self.timelines),
            Tracked(self.ledger.borrow()),
        );
        proof {
            self.lemma_unchanged_except_preserves_locs_and_pins(old(self), sid, true);
        }
        res
    }

    pub fn rdma_revoke_grant(&mut self, mw_id: MwId, revoke_ticket: Ticket) -> (r: Result<
        RevokeFenceFrame,
        MonitorError,
    >)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).identity_preserved(old(self)),
            final(self).arena_count_spec() == old(self).arena_count_spec(),
            final(self).tier_count_spec() == old(self).tier_count_spec(),
            final(self).slots_spec() == old(self).slots_spec(),
            final(self).ro_slabs_unchanged(old(self)),
            final(self).timelines_spec() == old(self).timelines_spec(),
            final(self).fences_spec() == old(self).fences_spec(),
            final(self).pulls_spec() == old(self).pulls_spec(),
            final(self).ledger_spec() == old(self).ledger_spec(),
            match r {
                Err(_) => *final(self) == *old(self),
                Ok(_) => final(self).mws_spec().unchanged_except(&old(self).mws_spec(), mw_id)
                    && final(self).mws_spec().entry_spec(mw_id).state == MwState::Revoking
                    && final(self).mws_spec().entry_spec(mw_id).slot == old(
                    self,
                ).mws_spec().entry_spec(mw_id).slot && final(self).mws_spec().ghost_spec(mw_id)
                    == old(self).mws_spec().ghost_spec(mw_id),
            },
    {
        proof {
            self.timelines.lemma_well_formed_bounds(
                self.instance@.id(),
                self.node_id,
                &self.ledger@,
            );
        }
        self.mws.begin_revoke(
            mw_id,
            revoke_ticket,
            &self.timelines,
            Ghost(self.instance@.id()),
            Ghost(self.versions@.instance_id()),
            Ghost(self.node_id),
        )
    }

    proof fn preserve_cert_modes_after_revoke(
        modes: Seq<u8>,
        slots_before: &SlotTable,
        slots_after: &SlotTable,
        l0: &KnowledgeLedger,
        l1: &KnowledgeLedger,
        node_id: NodeId,
        sid: SlotId,
    )
        requires
            l1.extends(*l0),
            slots_after.len_spec() == slots_before.len_spec(),
            modes.len() == slots_after.len_spec(),
            slots_after.unchanged_except(slots_before, sid),
            slots_after.meta_spec(sid).state == slots_before.meta_spec(sid).state,
            slots_after.ghost_spec(sid).pending_write == slots_before.ghost_spec(sid).pending_write,
            forall|i: int|
                0 <= i < modes.len() ==> {
                    let s = SlotId(i as u32);
                    let mode = #[trigger] modes[i];
                    slots_before.meta_spec(s).state == STATE_SEALING ==> {
                        let pw = slots_before.ghost_spec(s).pending_write.unwrap();
                        &&& (mode == CERT_ON_OBSERVE ==> pw.writer.source.succeeds_on_observe())
                        &&& (mode == CERT_SUCCEEDED ==> event_succeeded(*l0, node_id, pw.writer))
                    }
                },
        ensures
            forall|i: int|
                0 <= i < modes.len() ==> {
                    let s = SlotId(i as u32);
                    let mode = #[trigger] modes[i];
                    slots_after.meta_spec(s).state == STATE_SEALING ==> {
                        let pw = slots_after.ghost_spec(s).pending_write.unwrap();
                        &&& (mode == CERT_ON_OBSERVE ==> pw.writer.source.succeeds_on_observe())
                        &&& (mode == CERT_SUCCEEDED ==> event_succeeded(*l1, node_id, pw.writer))
                    }
                },
    {
        KnowledgeLedger::lemma_extends_citations(*l0, *l1, node_id);
        assert forall|i: int| 0 <= i < modes.len() implies {
            let s = SlotId(i as u32);
            let mode = #[trigger] modes[i];
            slots_after.meta_spec(s).state == STATE_SEALING ==> {
                let pw = slots_after.ghost_spec(s).pending_write.unwrap();
                &&& (mode == CERT_ON_OBSERVE ==> pw.writer.source.succeeds_on_observe())
                &&& (mode == CERT_SUCCEEDED ==> event_succeeded(*l1, node_id, pw.writer))
            }
        } by {
            let s = SlotId(i as u32);
            if s != sid {
                assert(slots_after.meta_spec(s) == slots_before.meta_spec(s));
                assert(slots_after.ghost_spec(s) == slots_before.ghost_spec(s));
            }
        }
    }

    /// Complete IBTA Option-A unilateral revocation, internally minting the fence event,
    /// recording `RevokedToken`, and observing the fence completion.
    pub fn complete_rdma_revoke(&mut self, mw_id: MwId) -> (r: Result<(), MonitorError>)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).identity_preserved(old(self)),
            final(self).arena_count_spec() == old(self).arena_count_spec(),
            final(self).tier_count_spec() == old(self).tier_count_spec(),
            final(self).slots_locs_unchanged(old(self)),
            final(self).pin_shares_monotone(old(self)),
            final(self).ro_slabs_unchanged(old(self)),
            final(self).timelines_spec() == old(self).timelines_spec(),
            final(self).fences_spec() == old(self).fences_spec(),
            final(self).pulls_spec() == old(self).pulls_spec(),
            final(self).ledger_spec().extends(old(self).ledger_spec()),
            match r {
                Err(_) => final(self).mws_spec() == old(self).mws_spec(),
                Ok(()) => final(self).mws_spec().unchanged_except(&old(self).mws_spec(), mw_id)
                    && final(self).mws_spec().entry_spec(mw_id).state == MwState::Free,
            },
    {
        proof {
            self.timelines.lemma_well_formed_bounds(
                self.instance@.id(),
                self.node_id,
                &self.ledger@,
            );
            self.lemma_unchanged_except_preserves_locs_and_pins_refl();
        }
        let ghost l_before = self.ledger@;
        let Tracked(unused_fence) = self.take_fresh_event(
            Ghost(EventSourceKind::rdma_qp().source(0)),
        );
        let (sid, Tracked(fright)) = match self.mws.complete_revoke(
            mw_id,
            &self.timelines,
            Ghost(self.instance@.id()),
            Ghost(self.versions@.instance_id()),
            Ghost(self.node_id),
        ) {
            Ok(pair) => pair,
            Err(e) => return Err(e),
        };
        let res = self.slots.revoke_fenced_share(
            sid,
            Tracked(self.instance.borrow()),
            Tracked(fright),
            Tracked(unused_fence),
            Tracked(self.ledger.borrow_mut()),
            Ghost(self.versions@.instance_id()),
            Ghost(self.node_id),
            Ghost(&self.timelines),
        );
        proof {
            let id = self.instance@.id();
            self.timelines.lemma_well_formed_ledger_extends(
                id,
                self.node_id,
                &l_before,
                &self.ledger@,
            );
            Self::preserve_cert_modes_after_revoke(
                self.slot_cert_modes@,
                &old(self).slots,
                &self.slots,
                &l_before,
                &self.ledger@,
                self.node_id,
                sid,
            );
            self.ro_slabs.lemma_preserve_disjoint_writes(
                id,
                self.node_id,
                &l_before,
                &self.ledger@,
            );
            self.lemma_unchanged_except_preserves_locs_and_pins(old(self), sid, true);
        }
        res
    }

    /// Start a remote RDMA pull targeting `dst`, binding a fresh local version entry internally.
    pub fn begin_rdma_pull(
        &mut self,
        dst: &MutTicket,
        expected_bytes: u64,
        Ghost(bytes): Ghost<Seq<u8>>,
    ) -> (r: Result<PullId, MonitorError>)
        requires
            old(self).well_formed(),
            bytes.len() == expected_bytes,
        ensures
            final(self).well_formed(),
            final(self).identity_preserved(old(self)),
            final(self).arena_count_spec() == old(self).arena_count_spec(),
            final(self).tier_count_spec() == old(self).tier_count_spec(),
            final(self).slots_spec() == old(self).slots_spec(),
            final(self).ro_slabs_unchanged(old(self)),
            final(self).timelines_spec() == old(self).timelines_spec(),
            final(self).mws_spec() == old(self).mws_spec(),
            final(self).fences_spec() == old(self).fences_spec(),
            final(self).ledger_spec() == old(self).ledger_spec(),
    {
        if self.next_version > self.version_limit {
            return Err(MonitorError::SequenceExhausted);
        }
        let dm = match self.slots.slot_meta(dst.slot()) {
            Ok(m) => m,
            Err(e) => return Err(e),
        };
        if dm.generation != dst.generation() || dm.state != STATE_MUTABLE {
            return Err(MonitorError::InvalidState);
        }
        let cap = self.tiers[dm.tier.0 as usize].slot_bytes;
        if expected_bytes != cap {
            return Err(MonitorError::InvalidRange);
        }
        let ver = VersionId(self.next_version);
        let tracked vb: VersionBinding;
        proof {
            self.slots.lemma_slot_well_formed_at(
                dst.slot_spec(),
                self.instance@.id(),
                self.versions@.instance_id(),
                self.node_id,
                &self.timelines,
                &self.ledger@,
            );
            vb = self.versions.borrow_mut().bind_fresh(ver, bytes);
        }
        self.next_version = self.next_version + 1;
        let ghost dref = self.slots.slot_ref_spec(dst.slot_spec());
        self.pulls.start_pull(
            dst.slot(),
            dst.generation(),
            expected_bytes,
            Tracked(vb),
            Ghost(dref),
            Ghost(self.versions@.instance_id()),
            Ghost(&self.timelines),
        )
    }

    pub fn record_rdma_pull_shard(
        &mut self,
        pull_id: PullId,
        dst_offset: u64,
        byte_len: u64,
        read_ticket: Ticket,
        Ghost(piece): Ghost<ShardPiece>,
    ) -> (r: Result<(), MonitorError>)
        requires
            old(self).well_formed(),
            piece.dst_offset == dst_offset,
            piece.source_slot.sub_len == byte_len,
        ensures
            final(self).well_formed(),
            final(self).identity_preserved(old(self)),
            final(self).arena_count_spec() == old(self).arena_count_spec(),
            final(self).tier_count_spec() == old(self).tier_count_spec(),
            final(self).slots_spec() == old(self).slots_spec(),
            final(self).ro_slabs_unchanged(old(self)),
            final(self).timelines_spec() == old(self).timelines_spec(),
            final(self).mws_spec() == old(self).mws_spec(),
            final(self).fences_spec() == old(self).fences_spec(),
            final(self).ledger_spec() == old(self).ledger_spec(),
    {
        proof {
            self.timelines.lemma_well_formed_bounds(
                self.instance@.id(),
                self.node_id,
                &self.ledger@,
            );
        }
        self.pulls.record_shard(
            pull_id,
            dst_offset,
            byte_len,
            read_ticket,
            Ghost(piece),
            &self.timelines,
            Ghost(self.versions@.instance_id()),
        )
    }

    pub fn complete_rdma_pull(&mut self, pull_id: PullId) -> (r: Result<
        (SlotId, u64, Ticket, u32, Tracked<VersionBinding>, Ghost<Seq<ShardPiece>>),
        MonitorError,
    >)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).identity_preserved(old(self)),
            final(self).arena_count_spec() == old(self).arena_count_spec(),
            final(self).tier_count_spec() == old(self).tier_count_spec(),
            final(self).slots_spec() == old(self).slots_spec(),
            final(self).ro_slabs_unchanged(old(self)),
            final(self).timelines_spec() == old(self).timelines_spec(),
            final(self).mws_spec() == old(self).mws_spec(),
            final(self).fences_spec() == old(self).fences_spec(),
            final(self).ledger_spec() == old(self).ledger_spec(),
    {
        proof {
            self.timelines.lemma_well_formed_bounds(
                self.instance@.id(),
                self.node_id,
                &self.ledger@,
            );
        }
        self.pulls.complete_pull(pull_id, &self.timelines, Ghost(self.versions@.instance_id()))
    }

    // -----------------------------------------------------------------------
    // Read-Only Inspection
    // -----------------------------------------------------------------------
    pub fn slot_state(&self, slot: SlotId) -> (r: Result<SlotState, MonitorError>)
        requires
            self.well_formed(),
        ensures
            match r {
                Ok(st) => self.slots_spec().valid_slot_id(slot) && st.to_u8_spec()
                    == self.slots_spec().meta_spec(slot).state,
                Err(_) => !self.slots_spec().valid_slot_id(slot),
            },
    {
        proof {
            if self.slots.valid_slot_id(slot) {
                self.slots.lemma_slot_well_formed_at(
                    slot,
                    self.instance@.id(),
                    self.versions@.instance_id(),
                    self.node_id,
                    &self.timelines,
                    &self.ledger@,
                );
            }
        }
        self.slots.slot_state(slot)
    }

    pub fn slot_meta(&self, slot: SlotId) -> (r: Result<SlotMeta, MonitorError>)
        requires
            self.well_formed(),
        ensures
            match r {
                Ok(m) => self.slots_spec().valid_slot_id(slot) && m == self.slots_spec().meta_spec(
                    slot,
                ),
                Err(_) => !self.slots_spec().valid_slot_id(slot),
            },
    {
        self.slots.slot_meta(slot)
    }

    pub fn slot_frame_index(&self, slot: SlotId) -> (r: Result<u32, MonitorError>)
        requires
            self.well_formed(),
        ensures
            match r {
                Ok(fi) => self.slots_spec().valid_slot_id(slot) && fi
                    == self.slots_spec().frame_index_spec(slot),
                Err(_) => !self.slots_spec().valid_slot_id(slot),
            },
    {
        self.slots.frame_index(
            slot,
            Ghost(self.instance@.id()),
            Ghost(self.versions@.instance_id()),
            Ghost(self.node_id),
            Ghost(&self.timelines),
            Tracked(self.ledger.borrow()),
        )
    }

    pub fn is_slot_reclaimable(&self, slot: SlotId) -> (ok: bool)
        requires
            self.well_formed(),
    {
        self.slots.is_slot_reclaimable(
            slot,
            &self.timelines,
            Ghost(self.instance@.id()),
            Ghost(self.versions@.instance_id()),
            Ghost(self.node_id),
            Tracked(self.ledger.borrow()),
        )
    }

    pub fn arena_slot_bytes(&self, arena: ArenaId) -> (r: Result<u64, MonitorError>)
        requires
            self.well_formed(),
        ensures
            r matches Ok(b) ==> b > 0 && (arena.0 as nat) < self.arena_count_spec(),
    {
        let idx = arena.0 as usize;
        if idx >= self.arenas.len() {
            return Err(MonitorError::InvalidArena);
        }
        Ok(self.arenas[idx].slot_bytes)
    }

    pub fn tier_descriptor(&self, tier: TierId) -> (r: Result<TierDescriptor, MonitorError>)
        requires
            self.well_formed(),
        ensures
            r matches Ok(td) ==> (tier.0 as nat) < self.tier_count_spec() && td.id == tier
                && td.slot_bytes > 0,
    {
        let idx = tier.0 as usize;
        if idx >= self.tiers.len() {
            return Err(MonitorError::InvalidTier);
        }
        Ok(self.tiers[idx])
    }

    pub fn timeline_kind(&self, timeline: u16) -> (r: Option<TimelineKind>)
        requires
            self.well_formed(),
        ensures
            (timeline as usize) < self.timeline_count_spec() ==> r == Some(
                self.timelines_spec().kind_spec(timeline),
            ),
            (timeline as usize) >= self.timeline_count_spec() ==> r is None,
    {
        self.timelines.kind(timeline)
    }

    pub fn timeline_confirmed_seq(&self, timeline: u16) -> (r: Option<u64>)
        requires
            self.well_formed(),
    {
        proof {
            self.timelines.lemma_well_formed_bounds(
                self.instance@.id(),
                self.node_id,
                &self.ledger@,
            );
        }
        self.timelines.confirmed_seq(timeline)
    }

    pub fn timeline_next_seq(&self, timeline: u16) -> (r: Option<u64>)
        requires
            self.well_formed(),
    {
        proof {
            self.timelines.lemma_well_formed_bounds(
                self.instance@.id(),
                self.node_id,
                &self.ledger@,
            );
        }
        self.timelines.next_seq(timeline)
    }

    pub fn mw_entry(&self, mw_id: MwId) -> (r: Result<MwSlot, MonitorError>)
        requires
            self.well_formed(),
        ensures
            match r {
                Ok(s) => self.mws_spec().valid_mw_id(mw_id) && s == self.mws_spec().entry_spec(
                    mw_id,
                ),
                Err(_) => !self.mws_spec().valid_mw_id(mw_id),
            },
    {
        self.mws.entry(mw_id)
    }

    pub fn find_mw_by_grant_tag(&self, grant_tag: u64) -> (r: Option<MwId>)
        requires
            self.well_formed(),
        ensures
            r matches Some(mid) ==> self.mws_spec().valid_mw_id(mid) && self.mws_spec().entry_spec(
                mid,
            ).state != MwState::Free && self.mws_spec().entry_spec(mid).grant_tag == grant_tag,
    {
        self.mws.find_by_grant_tag(grant_tag)
    }

    pub fn locate(&self, key: ScopedKey) -> (replicas: Vec<(TierId, SlotId)>)
        requires
            self.well_formed(),
        ensures
            forall|i: int|
                0 <= i < replicas@.len() ==> {
                    let (tid, sid) = #[trigger] replicas@[i];
                    self.catalog_spec().view().contains_key(CatalogKey { scoped: key, tier: tid })
                        && self.catalog_spec().view()[CatalogKey { scoped: key, tier: tid }] == sid
                        && self.slots_spec().meta_spec(sid).tenant == key.tenant
                },
    {
        let mut out: Vec<(TierId, SlotId)> = Vec::new();
        let len = self.tiers.len();
        let mut t: usize = 0;
        while t < len
            invariant
                t <= len,
                len == self.tiers@.len(),
                self.well_formed(),
                forall|i: int|
                    0 <= i < out@.len() ==> {
                        let (tid, sid) = #[trigger] out@[i];
                        self.catalog_spec().view().contains_key(
                            CatalogKey { scoped: key, tier: tid },
                        ) && self.catalog_spec().view()[CatalogKey { scoped: key, tier: tid }]
                            == sid && self.slots_spec().meta_spec(sid).tenant == key.tenant
                    },
            decreases len - t,
        {
            let tid = TierId(t as u16);
            if let Some(sid) = self.catalog.lookup_scoped(key, tid) {
                out.push((tid, sid));
            }
            t += 1;
        }
        out
    }

    pub fn tier_stats(&self, tier: TierId) -> (r: Result<TierStats, MonitorError>)
        requires
            self.well_formed(),
    {
        if (tier.0 as usize) >= self.tiers.len() {
            return Err(MonitorError::InvalidTier);
        }
        Ok(self.slots.tier_stats(tier))
    }

    pub fn tenant_usage(&self, tenant: TenantId, arena: ArenaId, tier: TierId) -> (n: u32)
        requires
            self.well_formed(),
        ensures
            n == self.catalog_spec().used_frames_spec(tenant, arena, tier),
    {
        self.catalog.used_frames(tenant, arena, tier)
    }

    pub fn node_id(&self) -> (n: NodeId)
        ensures
            n == self.node_id_spec(),
    {
        self.node_id
    }

    pub fn arena_count(&self) -> (n: usize)
        ensures
            n as nat == self.arena_count_spec(),
    {
        self.arenas.len()
    }

    pub fn tier_count(&self) -> (n: usize)
        ensures
            n as nat == self.tier_count_spec(),
    {
        self.tiers.len()
    }

    pub fn slot_count(&self) -> (n: usize)
        ensures
            n as nat == self.slot_count_spec(),
    {
        self.slots.slot_count()
    }

    pub fn timeline_count(&self) -> (n: usize)
        ensures
            n as nat == self.timeline_count_spec(),
    {
        self.timelines.count()
    }

    pub fn slab_count(&self) -> (n: usize)
        ensures
            n as nat == self.slab_count_spec(),
    {
        self.ro_slabs.count()
    }
}

} // verus!
