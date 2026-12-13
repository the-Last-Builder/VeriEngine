//! Top-level verified `SlotMonitor` coordinating timelines, event fences,
//! slots, tenant-scoped catalog, read-only slabs, RDMA memory windows, remote
//! pulls, knowledge ledger, and write-once version ledger.
use crate::catalog::{Catalog, CatalogKey};
#[cfg(verus_only)]
use crate::provenance::event_succeeded;
use crate::provenance::{
    KnowledgeLedger, Knows, PendingWriteProof, ShardPiece, ShareLease, SlotToken, Submitted,
    Succeeded, UnusedEvent, UnusedShare, UnusedShareSet, ValueCertificate, VersionBinding,
    VersionLedger,
};
use crate::rdma::wire_cap::{GrantCapFrame, ReleaseCapFrame, RevokeFenceFrame};
use crate::rdma::{MwId, MwState, MwTable, PullId, PullTable};
use crate::ro_slab::{GatherPlan, RoSlabTable};
use crate::slot::{MutTicket, PinTicket, SlotMeta, SlotTable};
#[cfg(verus_only)]
use crate::timeline::timelines_monotone;
use crate::timeline::{EventFenceTable, FenceId, TimelineKind, TimelineTable};
use crate::types::{
    ArenaDescriptor, ArenaId, MonitorError, ScopedKey, SlabId, SlotId, SlotState, SubRange,
    TenantId, Ticket, TierDescriptor, TierId, TierKind, TierStats, VersionId, MAX_ARENAS,
    MAX_TIERS, STATE_MUTABLE, STATE_PUBLISHED, STATE_SEALING,
};
use vericache_tokens::storage_domain::{
    MemorySpace, NodeId, SlotLoc, SlotRef, TransferDomain, TransferEvent, TransferShare,
};
#[cfg(verus_only)]
use vericache_tokens::tracked::slot_base_frontier;
use vericache_tokens::tracked::{HistoryTokens, Slot};
use vstd::prelude::*;
use vstd::tokens::InstanceId;
#[cfg(verus_only)]
use vstd::tokens::{ElementToken, ISetToken, KeyValueToken};

verus! {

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
    timelines: TimelineTable,
    fences: EventFenceTable,
    slots: SlotTable,
    catalog: Catalog,
    ro_slabs: RoSlabTable,
    mws: MwTable,
    pulls: PullTable,
    instance: Tracked<HistoryTokens::Instance<TransferDomain>>,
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

    pub closed spec fn slot_count_spec(&self) -> nat {
        self.slots.len_spec()
    }

    pub closed spec fn timeline_count_spec(&self) -> nat {
        self.timelines.count_spec()
    }

    pub closed spec fn slab_count_spec(&self) -> nat {
        self.ro_slabs.count_spec()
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
        &&& self.next_version == self.versions@.next_version
        &&& self.shares_fresh_ok()
        &&& self.timelines.well_formed(id, self.node_id, &self.ledger@)
        &&& self.fences.well_formed(&self.timelines)
        &&& self.slots.well_formed(id, ver_id, self.node_id, &self.timelines, &self.ledger@)
        &&& self.catalog.well_formed()
        &&& self.catalog.matches_slots(&self.slots)
        &&& self.ro_slabs.well_formed(id, self.node_id, &self.ledger@)
        &&& self.mws.well_formed(id, ver_id, &self.timelines)
        &&& self.pulls.well_formed(ver_id, &self.timelines)
        &&& self.mws_coupled_ok()
    }

    /// Construct a fresh `SlotMonitor` from a node's `HistoryTokens` instance and
    /// its disjoint partition of `unused_shares`.
    pub fn new(
        node_id: NodeId,
        num_buckets: usize,
        Tracked(instance): Tracked<HistoryTokens::Instance<TransferDomain>>,
        Tracked(unused_shares): Tracked<UnusedShareSet>,
    ) -> (m: Self)
        requires
            num_buckets > 0,
            unused_shares.instance_id() == instance.id(),
            forall|seq: nat| #[trigger]
                unused_shares.set().contains(TransferShare { owner: node_id, seq }),
        ensures
            m.well_formed(),
            m.node_id_spec() == node_id,
            m.instance_id_spec() == instance.id(),
            m.arena_count_spec() == 0,
            m.tier_count_spec() == 0,
            m.slot_count_spec() == 0,
            m.timeline_count_spec() == 0,
    {
        let tracked ledger = KnowledgeLedger::empty(instance.id());
        let tracked versions = VersionLedger::initialize();
        Self {
            node_id,
            arenas: Vec::new(),
            tiers: Vec::new(),
            next_version: 1,
            timelines: TimelineTable::new(),
            fences: EventFenceTable::new(),
            slots: SlotTable::new(),
            catalog: Catalog::new(num_buckets),
            ro_slabs: RoSlabTable::new(),
            mws: MwTable::new(),
            pulls: PullTable::new(),
            instance: Tracked(instance),
            unused_shares: Tracked(unused_shares),
            next_share_seq: Ghost(0),
            ledger: Tracked(ledger),
            versions: Tracked(versions),
        }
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
            final(self).timelines == old(self).timelines,
            final(self).fences == old(self).fences,
            final(self).slots == old(self).slots,
            final(self).catalog == old(self).catalog,
            final(self).ro_slabs == old(self).ro_slabs,
            final(self).mws == old(self).mws,
            final(self).pulls == old(self).pulls,
            final(self).instance == old(self).instance,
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

    // -----------------------------------------------------------------------
    // Registration: Arenas, Tiers, Timelines, Read-Only Slabs
    // -----------------------------------------------------------------------
    pub fn register_arena(&mut self, slot_bytes: u64) -> (r: Result<ArenaId, MonitorError>)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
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
        ensures
            final(self).well_formed(),
            match r {
                Err(_) => *final(self) == *old(self),
                Ok((tid, first)) => {
                    &&& tid.0 as nat == old(self).tier_count_spec()
                    &&& final(self).tier_count_spec() == old(self).tier_count_spec() + 1
                    &&& first.0 as nat == old(self).slot_count_spec()
                    &&& final(self).slot_count_spec() == old(self).slot_count_spec() + num_slots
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
        Ok((tid, first))
    }

    pub fn register_timeline(&mut self, kind: TimelineKind) -> (r: Result<u16, MonitorError>)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            match r {
                Err(_) => *final(self) == *old(self),
                Ok(t) => t as nat == old(self).timeline_count_spec()
                    && final(self).timeline_count_spec() == old(self).timeline_count_spec() + 1,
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

    pub fn register_slab(
        &mut self,
        num_rows: u64,
        row_bytes: u64,
        backing_kind: TierKind,
        Tracked(token): Tracked<SlotToken>,
        Ghost(cert): Ghost<ValueCertificate>,
    ) -> (r: Result<SlabId, MonitorError>)
        requires
            old(self).well_formed(),
            token.well_formed(),
            token.instance_id() == old(self).instance_id_spec(),
            token.loc() == cert.slot.loc,
            cert.slot.is_full(),
            cert.slot.slot_len as nat == (num_rows as nat) * (row_bytes as nat),
            cert.proof == (crate::provenance::ValueProof::ReadOnlySlab {
                slab: SlabId(old(self).slab_count_spec() as u16),
                row: 0,
            }),
            crate::provenance::replica_valid(
                old(self).ledger_spec(),
                old(self).node_id_spec(),
                cert,
            ),
        ensures
            final(self).well_formed(),
            match r {
                Err(_) => *final(self) == *old(self),
                Ok(sid) => sid.0 as nat == old(self).slab_count_spec()
                    && final(self).slab_count_spec() == old(self).slab_count_spec() + 1,
            },
    {
        self.ro_slabs.register_slab(
            num_rows,
            row_bytes,
            backing_kind,
            Tracked(token),
            Ghost(cert),
            Ghost(self.instance@.id()),
            Ghost(self.node_id),
            Tracked(self.ledger.borrow()),
        )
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
            self.mws.well_formed(self.instance@.id(), self.versions@.instance_id(), t_before),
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
        self.mws.lemma_preserve_timelines_monotone(id, ver_id, t_before, &self.timelines);
        self.pulls.lemma_preserve_timelines_monotone(ver_id, t_before, &self.timelines);
    }

    // -----------------------------------------------------------------------
    // Timelines & Event Fences
    // -----------------------------------------------------------------------
    pub fn issue_ticket(
        &mut self,
        timeline: u16,
        Ghost(event): Ghost<TransferEvent>,
        Tracked(receipt): Tracked<Submitted>,
    ) -> (r: Result<Ticket, MonitorError>)
        requires
            old(self).well_formed(),
            receipt.instance_id() == old(self).instance_id_spec(),
            receipt.key() == event,
            // Caller guarantees newly issued event does not overwrite any Published/Sealing slot
            // or immutable ReadOnlySlab without coordinating via a mutable slot.
            forall|s: SlotId|
                old(self).slots_spec().valid_slot_id(s) ==> !receipt.value().access.writes.contains(
                    #[trigger] old(self).slots_spec().slot_loc_spec(s),
                ),
            forall|sl: SlabId|
                old(self).ro_slabs_spec().valid_slab_id(sl)
                    ==> !receipt.value().access.writes.contains(
                    #[trigger] old(self).ro_slabs_spec().slab_loc_spec(sl),
                ),
        ensures
            final(self).well_formed(),
            match r {
                Err(_) => *final(self) == *old(self),
                Ok(k) => final(self).timelines_spec().valid_ticket(k) && k != Ticket::NONE,
            },
    {
        let ghost t_before = self.timelines;
        let ghost l_before = self.ledger@;
        let k = match self.timelines.issue_ticket(
            timeline,
            Ghost(event),
            Tracked(receipt),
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
            assert(self.slots == old(self).slots_spec());
            assert(self.ro_slabs == old(self).ro_slabs_spec());
            assert forall|s: SlotId, e: TransferEvent|
                self.slots.valid_slot_id(s) && #[trigger] self.ledger@.submitted.dom().contains(e)
                    && !l_before.submitted.dom().contains(
                    e,
                ) implies !self.ledger@.submitted.map()[e].access.writes.contains(
                #[trigger] self.slots.slot_loc_spec(s),
            ) by {
                assert(e == event && self.ledger@.submitted.map()[e] == receipt.value());
                assert(old(self).slots_spec().slot_loc_spec(s) == self.slots.slot_loc_spec(s));
            }
            assert forall|sl: SlabId, e: TransferEvent|
                self.ro_slabs.valid_slab_id(sl) && #[trigger] self.ledger@.submitted.dom().contains(
                    e,
                ) && !l_before.submitted.dom().contains(
                    e,
                ) implies !self.ledger@.submitted.map()[e].access.writes.contains(
                #[trigger] self.ro_slabs.slab_loc_spec(sl),
            ) by {
                assert(e == event && self.ledger@.submitted.map()[e] == receipt.value());
                assert(old(self).ro_slabs_spec().slab_loc_spec(sl) == self.ro_slabs.slab_loc_spec(
                    sl,
                ));
            }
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
            self.ro_slabs.lemma_preserve_disjoint_writes(
                id,
                self.node_id,
                &l_before,
                &self.ledger@,
            );
            self.mws.lemma_preserve_timelines_monotone(id, ver_id, &t_before, &self.timelines);
            self.pulls.lemma_preserve_timelines_monotone(ver_id, &t_before, &self.timelines);
        }
        Ok(k)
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
            self.mws.well_formed(self.instance@.id(), self.versions@.instance_id(), t_before),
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
        self.mws.lemma_preserve_timelines_monotone(id, ver_id, t_before, &self.timelines);
        self.pulls.lemma_preserve_timelines_monotone(ver_id, t_before, &self.timelines);
    }

    pub fn advance_timeline(
        &mut self,
        timeline: u16,
        new_confirmed: u64,
        Tracked(knows): Tracked<Knows>,
        Tracked(succeeded): Tracked<Option<Succeeded>>,
    ) -> (r: Result<(), MonitorError>)
        requires
            old(self).well_formed(),
            knows.instance_id() == old(self).instance_id_spec(),
            forall|s: u64|
                (timeline as usize) < old(self).timeline_count_spec() && old(
                    self,
                ).timelines_spec().confirmed_seq_spec(timeline) < s <= new_confirmed && s < old(
                    self,
                ).timelines_spec().next_seq_spec(timeline) ==> #[trigger] old(
                    self,
                ).timelines_spec().observed(timeline, s, old(self).node_id_spec(), knows) || old(
                    self,
                ).timelines_spec().observed(
                    timeline,
                    s,
                    old(self).node_id_spec(),
                    old(self).ledger_spec().knows,
                ),
            match succeeded {
                None => true,
                Some(w) => w.instance_id() == old(self).instance_id_spec() && old(
                    self,
                ).ledger_spec().submitted.dom().contains(w.event()),
            },
        ensures
            final(self).well_formed(),
            match r {
                Err(_) => *final(self) == *old(self),
                Ok(()) => final(self).timelines_spec().confirmed_seq_spec(timeline)
                    == new_confirmed,
            },
    {
        let ghost t_before = self.timelines;
        let ghost l_before = self.ledger@;
        proof {
            assert forall|s: u64|
                (timeline as usize) < self.timelines.count_spec()
                    && self.timelines.confirmed_seq_spec(timeline) < s <= new_confirmed && s
                    < self.timelines.next_seq_spec(
                    timeline,
                ) implies #[trigger] self.timelines.observed(timeline, s, self.node_id, knows)
                || self.timelines.observed(timeline, s, self.node_id, self.ledger@.knows) by {
                assert(old(self).timelines_spec().observed(
                    timeline,
                    s,
                    old(self).node_id_spec(),
                    knows,
                ) || old(self).timelines_spec().observed(
                    timeline,
                    s,
                    old(self).node_id_spec(),
                    old(self).ledger_spec().knows,
                ));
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
            let ghost l_mid = self.ledger@;
            if let Some(w) = succeeded {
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
        }
        Ok(())
    }

    pub fn complete_timeline_seq(
        &mut self,
        timeline: u16,
        completed_seq: u64,
        Tracked(knows): Tracked<Knows>,
        Tracked(succeeded): Tracked<Option<Succeeded>>,
    ) -> (r: Result<u64, MonitorError>)
        requires
            old(self).well_formed(),
            knows.instance_id() == old(self).instance_id_spec(),
            old(self).timelines_spec().issued(timeline, completed_seq) ==> old(
                self,
            ).timelines_spec().observed(timeline, completed_seq, old(self).node_id_spec(), knows),
            match succeeded {
                None => true,
                Some(w) => w.instance_id() == old(self).instance_id_spec() && old(
                    self,
                ).ledger_spec().submitted.dom().contains(w.event()),
            },
        ensures
            final(self).well_formed(),
            match r {
                Err(_) => *final(self) == *old(self),
                Ok(adv) => final(self).timelines_spec().confirmed_seq_spec(timeline) == old(
                    self,
                ).timelines_spec().confirmed_seq_spec(timeline) + adv,
            },
    {
        let ghost t_before = self.timelines;
        let ghost l_before = self.ledger@;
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
            if let Some(w) = succeeded {
                self.ledger.borrow_mut().record_succeeded(w);
                KnowledgeLedger::lemma_extends_trans(l_before, l_mid, self.ledger@);
                self.timelines.lemma_well_formed_ledger_extends(
                    self.instance@.id(),
                    self.node_id,
                    &l_mid,
                    &self.ledger@,
                );
            }
            let id = self.instance@.id();
            let ver_id = self.versions@.instance_id();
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
            self.ro_slabs.lemma_preserve_disjoint_writes(
                id,
                self.node_id,
                &l_before,
                &self.ledger@,
            );
            self.mws.lemma_preserve_timelines_monotone(id, ver_id, &t_before, &self.timelines);
            self.pulls.lemma_preserve_timelines_monotone(ver_id, &t_before, &self.timelines);
        }
        Ok(adv)
    }

    pub fn allocate_fence(&mut self, ticket: Ticket) -> (r: Result<FenceId, MonitorError>)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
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
    {
        self.fences.retain_fence(id, Ghost(&self.timelines))
    }

    pub fn release_fence(&mut self, id: FenceId) -> (r: Result<(), MonitorError>)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
    {
        self.fences.release_fence(id, Ghost(&self.timelines))
    }

    pub fn retire_fence(&mut self, id: FenceId) -> (r: Result<(), MonitorError>)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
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

    // -----------------------------------------------------------------------
    // Slot Lifecycle & Move-Only Tickets
    // -----------------------------------------------------------------------
    pub fn alloc_mut(&mut self, tenant: TenantId, tier: TierId) -> (r: Result<
        MutTicket,
        MonitorError,
    >)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            match r {
                Err(_) => *final(self) == *old(self),
                Ok(tk) => final(self).slots_spec().meta_spec(tk.slot_spec()).state == STATE_MUTABLE
                    && final(self).slots_spec().meta_spec(tk.slot_spec()).tenant == tenant
                    && final(self).slots_spec().meta_spec(tk.slot_spec()).tier == tier,
            },
    {
        if (tier.0 as usize) >= self.tiers.len() {
            return Err(MonitorError::InvalidTier);
        }
        self.slots.alloc_mut(
            tenant,
            tier,
            &self.timelines,
            Ghost(self.instance@.id()),
            Ghost(self.versions@.instance_id()),
            Ghost(self.node_id),
            Tracked(self.ledger.borrow()),
        )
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
            match r {
                Err(_) => *final(self) == *old(self),
                Ok(tk) => final(self).slots_spec().meta_spec(tk.slot_spec()).state == STATE_MUTABLE
                    && final(self).slots_spec().meta_spec(tk.slot_spec()).tenant == tenant
                    && final(self).slots_spec().meta_spec(tk.slot_spec()).tier == tier,
            },
    {
        if (tier.0 as usize) >= self.tiers.len() {
            return Err(MonitorError::InvalidTier);
        }
        self.slots.alloc_mut_ordered_handoff(
            tenant,
            tier,
            target_timeline,
            &self.timelines,
            Ghost(self.instance@.id()),
            Ghost(self.versions@.instance_id()),
            Ghost(self.node_id),
            Tracked(self.ledger.borrow()),
        )
    }

    pub fn seal_mut(
        &mut self,
        ticket: MutTicket,
        key: ScopedKey,
        write_ticket: Ticket,
        Ghost(pending_write): Ghost<PendingWriteProof>,
    ) -> (r: Result<PinTicket, MonitorError>)
        requires
            old(self).well_formed(),
            old(self).slots_spec().valid_slot_id(ticket.slot_spec()) ==> {
                let sref = old(self).slots_spec().slot_ref_spec(ticket.slot_spec());
                &&& pending_write.certificate.slot == sref
                &&& pending_write.pending(old(self).ledger_spec(), old(self).node_id_spec())
                &&& (write_ticket == Ticket::NONE ==> old(self).ledger_spec().citations(
                    old(self).node_id_spec(),
                ).contains(pending_write.writer))
                &&& (write_ticket != Ticket::NONE ==> old(self).timelines_spec().event_at_spec(
                    write_ticket.timeline,
                    write_ticket.seq,
                ) == pending_write.writer)
                &&& match slot_base_frontier(
                    old(self).slots_spec().ghost_spec(ticket.slot_spec()).token.value(),
                ).last_writer {
                    None => true,
                    Some(w) => old(self).ledger_spec().citations(old(self).node_id_spec()).contains(
                        w,
                    ) || (write_ticket != Ticket::NONE && old(self).timelines_spec().ticket_covers(
                        write_ticket,
                        w,
                    )),
                }
            },
        ensures
            final(self).well_formed(),
            match r {
                Err(_) => true,
                Ok(pin) => final(self).slots_spec().meta_spec(pin.slot_spec()).state
                    == STATE_SEALING && final(self).slots_spec().meta_spec(pin.slot_spec()).key
                    == key,
            },
    {
        let Tracked(fresh) = self.take_fresh_share();
        self.slots.seal_mut(
            ticket,
            key,
            write_ticket,
            Ghost(pending_write),
            &self.timelines,
            Tracked(self.instance.borrow()),
            Tracked(fresh),
            Ghost(self.versions@.instance_id()),
            Ghost(self.node_id),
            Tracked(self.ledger.borrow()),
        )
    }

    pub fn publish_slot(&mut self, slot: SlotId) -> (r: Result<VersionId, MonitorError>)
        requires
            old(self).well_formed(),
            old(self).slots_spec().valid_slot_id(slot) && old(self).slots_spec().meta_spec(
                slot,
            ).state == STATE_SEALING ==> {
                let pw = old(self).slots_spec().ghost_spec(slot).pending_write.unwrap();
                old(self).timelines_spec().retired(
                    old(self).slots_spec().meta_spec(slot).last_write_ticket,
                ) ==> event_succeeded(old(self).ledger_spec(), old(self).node_id_spec(), pw.writer)
            },
        ensures
            final(self).well_formed(),
            match r {
                Err(_) => *final(self) == *old(self),
                Ok(ver) => final(self).slots_spec().meta_spec(slot).state == STATE_PUBLISHED
                    && final(self).slots_spec().meta_spec(slot).version == ver,
            },
    {
        let meta = match self.slots.slot_meta(slot) {
            Ok(m) => m,
            Err(e) => return Err(e),
        };
        if meta.state != STATE_SEALING {
            return Err(MonitorError::InvalidState);
        }
        if self.catalog.lookup_scoped(meta.key, meta.tier).is_some() {
            return Err(MonitorError::AlreadyExists);
        }
        if self.catalog.used_frames(meta.key.tenant, meta.key.arena, meta.tier) == u32::MAX {
            return Err(MonitorError::CapacityExhausted);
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
        self.next_version = self.next_version + 1;
        Ok(published_ver)
    }

    pub fn pin(&mut self, key: ScopedKey, tier: TierId) -> (r: Result<PinTicket, MonitorError>)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            match r {
                Err(_) => true,
                Ok(pin) => {
                    let sid = pin.slot_spec();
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
            None => return Err(MonitorError::NotFound),
        };
        let Tracked(fresh) = self.take_fresh_share();
        self.slots.pin_slot(
            sid,
            Tracked(self.instance.borrow()),
            Tracked(fresh),
            Ghost(self.versions@.instance_id()),
            Ghost(self.node_id),
            Ghost(&self.timelines),
            Tracked(self.ledger.borrow()),
        )
    }

    pub fn release_pin(&mut self, ticket: PinTicket) -> (r: Result<(), MonitorError>)
        requires
            old(self).well_formed(),
            old(self).slots_spec().valid_slot_id(ticket.slot_spec()),
            ticket.valid_for(
                old(self).instance_id_spec(),
                ticket.slot_spec(),
                old(self).slots_spec().meta_spec(ticket.slot_spec()).generation,
                old(self).slots_spec().slot_loc_spec(ticket.slot_spec()),
            ),
            old(self).slots_spec().ghost_spec(ticket.slot_spec()).active_pin_shares.contains(
                ticket.lease_spec().share(),
            ),
            forall|e: TransferEvent| #[trigger]
                ticket.lease_spec().frontier().readers.contains(e) ==> old(
                    self,
                ).ledger_spec().citations(old(self).node_id_spec()).contains(e) || old(
                    self,
                ).slots_spec().meta_spec(ticket.slot_spec()).read_tickets_cover(
                    old(self).slots_spec().overflow_spec(ticket.slot_spec()),
                    &old(self).timelines_spec(),
                    e,
                ),
        ensures
            final(self).well_formed(),
            r is Ok,
    {
        self.slots.release_pin(
            ticket,
            Tracked(self.instance.borrow()),
            Ghost(self.versions@.instance_id()),
            Ghost(self.node_id),
            Ghost(&self.timelines),
            Tracked(self.ledger.borrow()),
        )
    }

    pub fn free_mut(&mut self, ticket: MutTicket, write_ticket: Option<Ticket>) -> (r: Result<
        (),
        MonitorError,
    >)
        requires
            old(self).well_formed(),
            old(self).slots_spec().valid_slot_id(ticket.slot_spec()) ==> match write_ticket {
                None => true,
                Some(wt) => match slot_base_frontier(
                    old(self).slots_spec().ghost_spec(ticket.slot_spec()).token.value(),
                ).last_writer {
                    None => true,
                    Some(w) => old(self).ledger_spec().citations(old(self).node_id_spec()).contains(
                        w,
                    ) || (wt != Ticket::NONE && old(self).timelines_spec().ticket_covers(wt, w)),
                },
            },
        ensures
            final(self).well_formed(),
    {
        self.slots.free_mut(
            ticket,
            write_ticket,
            &self.timelines,
            Ghost(self.instance@.id()),
            Ghost(self.versions@.instance_id()),
            Ghost(self.node_id),
            Tracked(self.ledger.borrow()),
        )
    }

    pub fn record_read(&mut self, ticket: &PinTicket, read_ticket: Ticket) -> (r: Result<
        (),
        MonitorError,
    >)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
    {
        self.slots.record_read(
            ticket,
            read_ticket,
            &self.timelines,
            Ghost(self.instance@.id()),
            Ghost(self.versions@.instance_id()),
            Ghost(self.node_id),
            Tracked(self.ledger.borrow()),
        )
    }

    pub fn evict(&mut self, key: ScopedKey, tier: TierId, unlink_if_pinned: bool) -> (r: Result<
        SlotId,
        MonitorError,
    >)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            match r {
                Err(_) => *final(self) == *old(self),
                Ok(sid) => !final(self).catalog_spec().view().contains_key(
                    CatalogKey { scoped: key, tier },
                ) && final(self).slots_spec().meta_spec(sid).state == crate::types::STATE_DRAINING,
            },
    {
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
            broadcast use vstd::map::group_map_lemmas;

            assert(rem is Ok);
            assert(self.catalog.matches_slots(&self.slots));
        }
        Ok(sid)
    }

    pub fn reclaim_slot(&mut self, slot: SlotId) -> (r: Result<(), MonitorError>)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            match r {
                Err(_) => *final(self) == *old(self),
                Ok(()) => final(self).slots_spec().meta_spec(slot).state
                    == crate::types::STATE_EMPTY,
            },
    {
        self.slots.reclaim_slot(
            slot,
            &self.timelines,
            Ghost(self.instance@.id()),
            Ghost(self.versions@.instance_id()),
            Ghost(self.node_id),
            Tracked(self.ledger.borrow()),
        )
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

    pub fn complete_copy(&mut self, src: &PinTicket, dst: &MutTicket, copy_ticket: Ticket) -> (r:
        Result<(), MonitorError>)
        requires
            old(self).well_formed(),
            old(self).slots_spec().valid_slot_id(dst.slot_spec()) ==> match slot_base_frontier(
                old(self).slots_spec().ghost_spec(dst.slot_spec()).token.value(),
            ).last_writer {
                None => true,
                Some(w) => old(self).ledger_spec().citations(old(self).node_id_spec()).contains(w)
                    || (copy_ticket != Ticket::NONE && old(self).timelines_spec().ticket_covers(
                    copy_ticket,
                    w,
                )),
            },
        ensures
            final(self).well_formed(),
    {
        if src.slot().0 == dst.slot().0 {
            return Err(MonitorError::InvalidArgument);
        }
        if let Err(e) = self.slots.record_read(
            src,
            copy_ticket,
            &self.timelines,
            Ghost(self.instance@.id()),
            Ghost(self.versions@.instance_id()),
            Ghost(self.node_id),
            Tracked(self.ledger.borrow()),
        ) {
            return Err(e);
        }
        self.slots.record_mut_write(
            dst,
            copy_ticket,
            &self.timelines,
            Ghost(self.instance@.id()),
            Ghost(self.versions@.instance_id()),
            Ghost(self.node_id),
            Tracked(self.ledger.borrow()),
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
            match r {
                Err(_) => true,
                Ok((mw_id, frame, lease)) => {
                    &&& final(self).mws_spec().valid_mw_id(mw_id)
                    &&& final(self).mws_spec().entry_spec(mw_id).state == MwState::Binding
                    &&& final(self).mws_spec().entry_spec(mw_id).slot == slot
                    &&& frame.range == range
                    &&& lease@.well_formed()
                    &&& lease@.loc() == final(self).slots_spec().slot_loc_spec(slot)
                },
            },
    {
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
                return Err(e);
            },
        };
        Ok((mw_id, frame, Tracked(lease)))
    }

    pub fn complete_rdma_bind(&mut self, mw_id: MwId) -> (r: Result<(), MonitorError>)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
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
            old(self).mws_spec().valid_mw_id(mw_id),
            old(self).mws_spec().entry_spec(mw_id).state == MwState::Bound,
            lease.well_formed(),
            lease.instance_id() == old(self).instance_id_spec(),
            lease.loc() == old(self).slots_spec().slot_loc_spec(
                old(self).mws_spec().entry_spec(mw_id).slot,
            ),
            Some(lease.share()) == old(self).mws_spec().ghost_spec(mw_id).share,
            forall|e: TransferEvent| #[trigger]
                lease.frontier().readers.contains(e) ==> old(self).ledger_spec().citations(
                    old(self).node_id_spec(),
                ).contains(e) || old(self).slots_spec().meta_spec(
                    old(self).mws_spec().entry_spec(mw_id).slot,
                ).read_tickets_cover(
                    old(self).slots_spec().overflow_spec(
                        old(self).mws_spec().entry_spec(mw_id).slot,
                    ),
                    &old(self).timelines_spec(),
                    e,
                ),
        ensures
            final(self).well_formed(),
    {
        let sid = match self.mws.complete_cooperative_release(
            mw_id,
            frame,
            Ghost(self.instance@.id()),
            Ghost(self.versions@.instance_id()),
            Ghost(&self.timelines),
        ) {
            Ok(s) => s,
            Err(e) => return Err(e),
        };
        self.slots.release_fenced_share(
            sid,
            Tracked(self.instance.borrow()),
            Tracked(lease),
            Ghost(self.versions@.instance_id()),
            Ghost(self.node_id),
            Ghost(&self.timelines),
            Tracked(self.ledger.borrow()),
        )
    }

    pub fn rdma_revoke_grant(&mut self, mw_id: MwId, revoke_ticket: Ticket) -> (r: Result<
        RevokeFenceFrame,
        MonitorError,
    >)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            r matches Ok(_) ==> final(self).mws_spec().entry_spec(mw_id).state == MwState::Revoking,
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
        )
    }

    pub fn complete_rdma_revoke(
        &mut self,
        mw_id: MwId,
        Tracked(unused_fence): Tracked<UnusedEvent>,
        Tracked(fence_knows): Tracked<Knows>,
    ) -> (r: Result<(), MonitorError>)
        requires
            old(self).well_formed(),
            unused_fence.instance_id() == old(self).instance_id_spec(),
            fence_knows.instance_id() == old(self).instance_id_spec(),
            fence_knows.set().contains((old(self).node_id_spec(), unused_fence.element())),
        ensures
            final(self).well_formed(),
    {
        proof {
            self.timelines.lemma_well_formed_bounds(
                self.instance@.id(),
                self.node_id,
                &self.ledger@,
            );
        }
        let ghost l_before = self.ledger@;
        let (sid, Tracked(fright)) = match self.mws.complete_revoke(
            mw_id,
            &self.timelines,
            Ghost(self.instance@.id()),
            Ghost(self.versions@.instance_id()),
        ) {
            Ok(pair) => pair,
            Err(e) => return Err(e),
        };
        let res = self.slots.revoke_fenced_share(
            sid,
            Tracked(self.instance.borrow()),
            Tracked(fright),
            Tracked(unused_fence),
            Tracked(fence_knows),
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
            self.ro_slabs.lemma_preserve_disjoint_writes(
                id,
                self.node_id,
                &l_before,
                &self.ledger@,
            );
        }
        res
    }

    pub fn rdma_pull_grant(
        &mut self,
        dst: &MutTicket,
        expected_bytes: u64,
        Tracked(version_binding): Tracked<VersionBinding>,
    ) -> (r: Result<PullId, MonitorError>)
        requires
            old(self).well_formed(),
            version_binding.instance_id() == old(self).version_instance_id_spec(),
            version_binding.value().len() == expected_bytes,
        ensures
            final(self).well_formed(),
    {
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
        proof {
            self.slots.lemma_slot_well_formed_at(
                dst.slot_spec(),
                self.instance@.id(),
                self.versions@.instance_id(),
                self.node_id,
                &self.timelines,
                &self.ledger@,
            );
        }
        let ghost dref = self.slots.slot_ref_spec(dst.slot_spec());
        self.pulls.start_pull(
            dst.slot(),
            dst.generation(),
            expected_bytes,
            Tracked(version_binding),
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
}

} // verus!
