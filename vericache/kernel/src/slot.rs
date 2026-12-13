//! Slot metadata, ghost state, move-only unforgeable `PinTicket` and
//! `MutTicket`, observed reclamation, ordered handoff, and `SlotTable`.
#[cfg(verus_only)]
use crate::provenance::{
    event_succeeded, preserves_slot, replica_survives_disjoint_writes, replica_valid,
};
use crate::provenance::{
    FenceRight, KnowledgeLedger, Knows, PendingWriteProof, ShareLease, SlotToken, UnusedEvent,
    UnusedShare, UnusedShareSet, ValueCertificate, VersionBinding, VersionLedger,
};
use crate::timeline::TimelineTable;
#[cfg(verus_only)]
use crate::timeline::{
    lemma_monotone_preserves_ticket, lemma_monotone_preserves_ticket_covers, timelines_monotone,
};
use crate::types::{
    ArenaId, MonitorError, ScopedKey, SlotId, SlotState, TenantId, Ticket, TierId, TierStats,
    VersionId, FLAG_READ_OVERFLOW, INLINE_READ_TICKETS, MAX_SLOTS, STATE_DRAINING, STATE_EMPTY,
    STATE_MUTABLE, STATE_PUBLISHED, STATE_SEALING,
};
use vericache_tokens::storage_domain::{
    MemorySpace, NodeId, SlotLoc, SlotRef, TransferDomain, TransferEvent, TransferShare,
};
#[cfg(verus_only)]
use vericache_tokens::tracked::{ordered_or_absent, slot_base_frontier};
use vericache_tokens::tracked::{Frontier, HistoryTokenTransitions, HistoryTokens, Slot};
use vstd::prelude::*;
use vstd::tokens::InstanceId;
#[cfg(verus_only)]
use vstd::tokens::{ElementToken, ISetToken};

verus! {

pub open spec fn set_to_iset<T>(s: Set<T>) -> ISet<T> {
    ISet::new(|x: T| s.contains(x))
}

proof fn lemma_set_to_iset_nonempty<T>(s: Set<T>)
    requires
        s.len() > 0,
    ensures
        set_to_iset(s) != ISet::<T>::empty(),
{
    broadcast use vstd::iset::group_iset_lemmas, vstd::set::group_set_lemmas;

    let x = s.choose();
    assert(set_to_iset(s).contains(x));
}

proof fn lemma_set_to_iset_remove<T>(s: Set<T>, x: T)
    requires
        s.contains(x),
    ensures
        set_to_iset(s).remove(x) == set_to_iset(s.remove(x)),
        (s.len() == 1) <==> (set_to_iset(s).remove(x) == ISet::<T>::empty()),
{
    broadcast use vstd::iset::group_iset_lemmas, vstd::set::group_set_lemmas;

    assert(set_to_iset(s).remove(x) =~= set_to_iset(s.remove(x)));
    if s.len() == 1 {
        assert(s.remove(x).len() == 0);
        assert(s.remove(x) =~= Set::empty());
        assert(set_to_iset(s.remove(x)) =~= ISet::empty());
    } else {
        assert(s.remove(x).len() > 0);
        lemma_set_to_iset_nonempty(s.remove(x));
    }
}

// ---------------------------------------------------------------------------
// Move-only Unforgeable Capabilities: MutTicket & PinTicket
// ---------------------------------------------------------------------------
/// Linear tracked authority proving ownership of an active mutable slot allocation.
#[cfg_attr(not(verus_only), allow(dead_code))]
pub tracked struct MutRight {
    ghost instance: InstanceId,
    ghost slot: SlotId,
    ghost generation: u64,
    ghost loc: SlotLoc,
}

impl MutRight {
    pub closed spec fn instance_id(self) -> InstanceId {
        self.instance
    }

    pub closed spec fn slot_id(self) -> SlotId {
        self.slot
    }

    pub closed spec fn generation_spec(self) -> u64 {
        self.generation
    }

    pub closed spec fn loc_spec(self) -> SlotLoc {
        self.loc
    }

    pub(crate) proof fn mint(
        instance: InstanceId,
        slot: SlotId,
        generation: u64,
        loc: SlotLoc,
    ) -> (tracked r: Self)
        ensures
            r.instance_id() == instance,
            r.slot_id() == slot,
            r.generation_spec() == generation,
            r.loc_spec() == loc,
    {
        Self { instance, slot, generation, loc }
    }
}

/// Move-only, unforgeable write ticket (non-`Copy`, non-`Clone`, private fields).
pub struct MutTicket {
    slot: SlotId,
    generation: u64,
    arena: ArenaId,
    tier: TierId,
    frame_index: u32,
    mut_right: Tracked<MutRight>,
}

impl MutTicket {
    pub closed spec fn slot_spec(&self) -> SlotId {
        self.slot
    }

    pub closed spec fn generation_spec(&self) -> u64 {
        self.generation
    }

    pub closed spec fn arena_spec(&self) -> ArenaId {
        self.arena
    }

    pub closed spec fn tier_spec(&self) -> TierId {
        self.tier
    }

    pub closed spec fn frame_index_spec(&self) -> u32 {
        self.frame_index
    }

    pub closed spec fn right_spec(&self) -> MutRight {
        self.mut_right@
    }

    pub open spec fn valid_for(
        self,
        id: InstanceId,
        slot: SlotId,
        generation: u64,
        loc: SlotLoc,
    ) -> bool {
        &&& self.slot_spec() == slot
        &&& self.generation_spec() == generation
        &&& self.right_spec().instance_id() == id
        &&& self.right_spec().slot_id() == slot
        &&& self.right_spec().generation_spec() == generation
        &&& self.right_spec().loc_spec() == loc
    }

    pub fn slot(&self) -> (s: SlotId)
        ensures
            s == self.slot_spec(),
    {
        self.slot
    }

    pub fn generation(&self) -> (g: u64)
        ensures
            g == self.generation_spec(),
    {
        self.generation
    }

    pub fn arena(&self) -> (a: ArenaId)
        ensures
            a == self.arena_spec(),
    {
        self.arena
    }

    pub fn tier(&self) -> (t: TierId)
        ensures
            t == self.tier_spec(),
    {
        self.tier
    }

    pub fn frame_index(&self) -> (f: u32)
        ensures
            f == self.frame_index_spec(),
    {
        self.frame_index
    }

    pub(crate) fn new_internal(
        slot: SlotId,
        generation: u64,
        arena: ArenaId,
        tier: TierId,
        frame_index: u32,
        mut_right: Tracked<MutRight>,
    ) -> (t: Self)
        ensures
            t.slot_spec() == slot,
            t.generation_spec() == generation,
            t.arena_spec() == arena,
            t.tier_spec() == tier,
            t.frame_index_spec() == frame_index,
            t.right_spec() == mut_right@,
    {
        Self { slot, generation, arena, tier, frame_index, mut_right }
    }
}

/// Move-only, unforgeable read pin ticket (non-`Copy`, non-`Clone`, private fields).
pub struct PinTicket {
    slot: SlotId,
    generation: u64,
    arena: ArenaId,
    tier: TierId,
    frame_index: u32,
    lease_share: Tracked<ShareLease>,
}

impl PinTicket {
    pub closed spec fn slot_spec(&self) -> SlotId {
        self.slot
    }

    pub closed spec fn generation_spec(&self) -> u64 {
        self.generation
    }

    pub closed spec fn arena_spec(&self) -> ArenaId {
        self.arena
    }

    pub closed spec fn tier_spec(&self) -> TierId {
        self.tier
    }

    pub closed spec fn frame_index_spec(&self) -> u32 {
        self.frame_index
    }

    pub closed spec fn lease_spec(&self) -> ShareLease {
        self.lease_share@
    }

    pub open spec fn valid_for(
        self,
        id: InstanceId,
        slot: SlotId,
        generation: u64,
        loc: SlotLoc,
    ) -> bool {
        &&& self.slot_spec() == slot
        &&& self.generation_spec() == generation
        &&& self.lease_spec().well_formed()
        &&& self.lease_spec().instance_id() == id
        &&& self.lease_spec().loc() == loc
    }

    pub fn slot(&self) -> (s: SlotId)
        ensures
            s == self.slot_spec(),
    {
        self.slot
    }

    pub fn generation(&self) -> (g: u64)
        ensures
            g == self.generation_spec(),
    {
        self.generation
    }

    pub fn arena(&self) -> (a: ArenaId)
        ensures
            a == self.arena_spec(),
    {
        self.arena
    }

    pub fn tier(&self) -> (t: TierId)
        ensures
            t == self.tier_spec(),
    {
        self.tier
    }

    pub fn frame_index(&self) -> (f: u32)
        ensures
            f == self.frame_index_spec(),
    {
        self.frame_index
    }

    pub(crate) fn new_internal(
        slot: SlotId,
        generation: u64,
        arena: ArenaId,
        tier: TierId,
        frame_index: u32,
        lease_share: Tracked<ShareLease>,
    ) -> (t: Self)
        ensures
            t.slot_spec() == slot,
            t.generation_spec() == generation,
            t.arena_spec() == arena,
            t.tier_spec() == tier,
            t.frame_index_spec() == frame_index,
            t.lease_spec() == lease_share@,
    {
        Self { slot, generation, arena, tier, frame_index, lease_share }
    }
}

// ---------------------------------------------------------------------------
// SlotMeta & SlotGhost
// ---------------------------------------------------------------------------
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlotMeta {
    pub state: u8,
    pub flags: u8,
    pub arena: ArenaId,
    pub tier: TierId,
    pub tenant: TenantId,
    pub key: ScopedKey,
    pub version: VersionId,
    pub generation: u64,
    pub active_local_pins: u32,
    pub active_fenced_leases: u16,
    pub last_write_ticket: Ticket,
    pub inline_read_tickets: [Ticket; INLINE_READ_TICKETS],
}

pub tracked struct SlotGhost {
    pub ghost slot_ref: SlotRef,
    pub tracked token: SlotToken,
    pub ghost cert: Option<ValueCertificate>,
    pub tracked version_binding: Option<VersionBinding>,
    pub ghost pending_write: Option<PendingWriteProof>,
    pub ghost active_pin_shares: Set<TransferShare>,
    pub ghost active_fenced_shares: Set<TransferShare>,
}

impl SlotMeta {
    pub open spec fn overflow(self) -> bool {
        (self.flags & FLAG_READ_OVERFLOW) != 0
    }

    pub open spec fn overflow_bounded(ovf: Seq<u64>, timelines: &TimelineTable) -> bool {
        &&& ovf.len() <= timelines.count_spec()
        &&& forall|t: int|
            0 <= t < ovf.len() ==> #[trigger] ovf[t] < timelines.next_seq_spec(t as u16)
    }

    pub open spec fn overflow_retired(ovf: Seq<u64>, timelines: &TimelineTable) -> bool {
        forall|t: int|
            0 <= t < ovf.len() ==> #[trigger] ovf[t] == 0 || ((t as nat) < timelines.count_spec()
                && ovf[t] <= timelines.confirmed_seq_spec(t as u16))
    }

    pub open spec fn inline_reads_retired(self, timelines: &TimelineTable) -> bool {
        forall|i: int| 0 <= i < 4 ==> timelines.retired(#[trigger] self.inline_read_tickets[i])
    }

    pub open spec fn valid_tickets(self, timelines: &TimelineTable) -> bool {
        &&& timelines.valid_ticket(self.last_write_ticket)
        &&& forall|i: int|
            0 <= i < 4 ==> timelines.valid_ticket(#[trigger] self.inline_read_tickets[i])
    }

    /// Observed Reclamation predicate: slot is unreferenced and every tracked
    /// write/read (inline or overflow) ticket has retired.
    pub open spec fn reclaimable(self, ovf: Seq<u64>, timelines: &TimelineTable) -> bool {
        &&& (self.state == STATE_EMPTY || self.state == STATE_DRAINING)
        &&& self.active_local_pins == 0
        &&& self.active_fenced_leases == 0
        &&& timelines.retired(self.last_write_ticket)
        &&& if self.overflow() {
            Self::overflow_retired(ovf, timelines)
        } else {
            self.inline_reads_retired(timelines)
        }
    }

    pub open spec fn ticket_ordered_on(
        k: Ticket,
        timelines: &TimelineTable,
        target_tl: u16,
    ) -> bool {
        timelines.retired(k) || (k != Ticket::NONE && k.timeline == target_tl && k.seq
            < timelines.next_seq_spec(target_tl))
    }

    /// Ordered Handoff predicate: same-FIFO-stream pipelining without overflow.
    pub open spec fn ordered_handoff_eligible(
        self,
        timelines: &TimelineTable,
        target_tl: u16,
    ) -> bool {
        &&& (target_tl as usize) < timelines.count_spec()
        &&& timelines.kind_spec(target_tl).is_fifo()
        &&& (self.state == STATE_EMPTY || self.state == STATE_DRAINING)
        &&& self.active_local_pins == 0
        &&& self.active_fenced_leases == 0
        &&& !self.overflow()
        &&& Self::ticket_ordered_on(self.last_write_ticket, timelines, target_tl)
        &&& forall|i: int|
            0 <= i < 4 ==> Self::ticket_ordered_on(
                #[trigger] self.inline_read_tickets[i],
                timelines,
                target_tl,
            )
    }

    pub open spec fn read_tickets_cover(
        self,
        ovf: Seq<u64>,
        timelines: &TimelineTable,
        e: TransferEvent,
    ) -> bool {
        if self.overflow() {
            exists|t: int|
                0 <= t < ovf.len() && #[trigger] ovf[t] > 0 && timelines.ticket_covers(
                    Ticket { timeline: t as u16, seq: ovf[t] },
                    e,
                )
        } else {
            exists|i: int|
                0 <= i < 4 && #[trigger] self.inline_read_tickets[i] != Ticket::NONE
                    && timelines.ticket_covers(self.inline_read_tickets[i], e)
        }
    }

    pub fn empty_meta(arena: ArenaId, tier: TierId) -> (m: Self)
        ensures
            m.state == STATE_EMPTY,
            m.flags == 0,
            m.arena == arena,
            m.tier == tier,
            m.generation == 1,
            m.active_local_pins == 0,
            m.active_fenced_leases == 0,
            m.last_write_ticket == Ticket::NONE,
            forall|i: int| 0 <= i < 4 ==> #[trigger] m.inline_read_tickets[i] == Ticket::NONE,
    {
        Self {
            state: STATE_EMPTY,
            flags: 0,
            arena,
            tier,
            tenant: TenantId::DEFAULT,
            key: ScopedKey::zero(),
            version: VersionId::NONE,
            generation: 1,
            active_local_pins: 0,
            active_fenced_leases: 0,
            last_write_ticket: Ticket::NONE,
            inline_read_tickets: [Ticket::NONE;4],
        }
    }

    pub fn is_reclaimable(&self, ovf: &[u64], timelines: &TimelineTable) -> (ok: bool)
        requires
            timelines.bounds_ok(),
            self.valid_tickets(timelines),
            Self::overflow_bounded(ovf@, timelines),
        ensures
            ok == self.reclaimable(ovf@, timelines),
    {
        if (self.state != STATE_EMPTY && self.state != STATE_DRAINING) || self.active_local_pins
            != 0 || self.active_fenced_leases != 0 || !timelines.is_retired(
            self.last_write_ticket,
        ) {
            return false;
        }
        if (self.flags & FLAG_READ_OVERFLOW) != 0 {
            proof {
                timelines.lemma_count_bounded();
            }
            let mut t: usize = 0;
            while t < ovf.len()
                invariant
                    t <= ovf@.len(),
                    self.overflow(),
                    timelines.bounds_ok(),
                    timelines.count_spec() <= crate::types::MAX_TIMELINES,
                    Self::overflow_bounded(ovf@, timelines),
                    forall|j: int|
                        0 <= j < t ==> #[trigger] ovf@[j] == 0 || ((j as nat)
                            < timelines.count_spec() && ovf@[j] <= timelines.confirmed_seq_spec(
                            j as u16,
                        )),
                decreases ovf@.len() - t,
            {
                let seq = ovf[t];
                if seq > 0 {
                    let conf = match timelines.confirmed_seq(t as u16) {
                        Some(c) => c,
                        None => return false,
                    };
                    if seq > conf {
                        assert(ovf@[t as int] > 0);
                        assert(ovf@[t as int] > timelines.confirmed_seq_spec(t as u16));
                        assert(!Self::overflow_retired(ovf@, timelines));
                        return false;
                    }
                }
                t += 1;
            }
            true
        } else {
            let mut i: usize = 0;
            while i < 4
                invariant
                    i <= 4,
                    !self.overflow(),
                    timelines.bounds_ok(),
                    self.valid_tickets(timelines),
                    forall|j: int|
                        0 <= j < i ==> timelines.retired(#[trigger] self.inline_read_tickets[j]),
                decreases 4 - i,
            {
                if !timelines.is_retired(self.inline_read_tickets[i]) {
                    assert(!timelines.retired(self.inline_read_tickets[i as int]));
                    assert(!self.inline_reads_retired(timelines));
                    return false;
                }
                i += 1;
            }
            true
        }
    }

    pub fn is_ordered_handoff_eligible(&self, timelines: &TimelineTable, target_tl: u16) -> (ok:
        bool)
        requires
            timelines.bounds_ok(),
            self.valid_tickets(timelines),
        ensures
            ok == self.ordered_handoff_eligible(timelines, target_tl),
    {
        let kind = match timelines.kind(target_tl) {
            Some(k) => k,
            None => return false,
        };
        if !kind.is_fifo_exec() || (self.state != STATE_EMPTY && self.state != STATE_DRAINING)
            || self.active_local_pins != 0 || self.active_fenced_leases != 0 || (self.flags
            & FLAG_READ_OVERFLOW) != 0 {
            return false;
        }
        let next_s = match timelines.next_seq(target_tl) {
            Some(n) => n,
            None => return false,
        };
        let lw = self.last_write_ticket;
        if !timelines.is_retired(lw) && !(lw.is_some() && lw.timeline == target_tl && lw.seq
            < next_s) {
            return false;
        }
        let mut i: usize = 0;
        while i < 4
            invariant
                i <= 4,
                timelines.bounds_ok(),
                self.valid_tickets(timelines),
                (target_tl as usize) < timelines.count_spec(),
                next_s == timelines.next_seq_spec(target_tl),
                forall|j: int|
                    0 <= j < i ==> Self::ticket_ordered_on(
                        #[trigger] self.inline_read_tickets[j],
                        timelines,
                        target_tl,
                    ),
            decreases 4 - i,
        {
            let k = self.inline_read_tickets[i];
            if !timelines.is_retired(k) && !(k.is_some() && k.timeline == target_tl && k.seq
                < next_s) {
                return false;
            }
            i += 1;
        }
        true
    }

    fn insert_overflow_ticket(ovf: &mut Vec<u64>, timelines: &TimelineTable, k: Ticket)
        requires
            timelines.bounds_ok(),
            timelines.valid_ticket(k),
            Self::overflow_bounded(old(ovf)@, timelines),
        ensures
            Self::overflow_bounded(final(ovf)@, timelines),
            final(ovf)@.len() >= old(ovf)@.len(),
            forall|t: int| 0 <= t < old(ovf)@.len() ==> #[trigger] final(ovf)@[t] >= old(ovf)@[t],
            k != Ticket::NONE ==> (k.timeline as usize) < final(ovf)@.len()
                && final(ovf)@[k.timeline as int] >= k.seq,
    {
        if k.is_none() {
            return;
        }
        let idx = k.timeline as usize;
        while ovf.len() <= idx
            invariant
                Self::overflow_bounded(ovf@, timelines),
                ovf@.len() >= old(ovf)@.len(),
                idx < timelines.count_spec(),
                timelines.bounds_ok(),
                forall|t: int| 0 <= t < old(ovf)@.len() ==> #[trigger] ovf@[t] == old(ovf)@[t],
            decreases (idx + 1) - ovf@.len(),
        {
            proof {
                timelines.lemma_bounds_props(ovf.len() as u16);
            }
            ovf.push(0);
        }
        if k.seq > ovf[idx] {
            ovf.set(idx, k.seq);
        }
    }

    fn promote_to_overflow(&mut self, ovf: &mut Vec<u64>, timelines: &TimelineTable)
        requires
            timelines.bounds_ok(),
            old(self).valid_tickets(timelines),
            !old(self).overflow(),
            Self::overflow_bounded(old(ovf)@, timelines),
        ensures
            final(self).overflow(),
            final(self).state == old(self).state,
            final(self).arena == old(self).arena,
            final(self).tier == old(self).tier,
            final(self).tenant == old(self).tenant,
            final(self).key == old(self).key,
            final(self).version == old(self).version,
            final(self).generation == old(self).generation,
            final(self).active_local_pins == old(self).active_local_pins,
            final(self).active_fenced_leases == old(self).active_fenced_leases,
            final(self).last_write_ticket == old(self).last_write_ticket,
            final(self).inline_read_tickets == old(self).inline_read_tickets,
            Self::overflow_bounded(final(ovf)@, timelines),
            forall|i: int|
                0 <= i < 4 && #[trigger] old(self).inline_read_tickets[i] != Ticket::NONE ==> {
                    let k = old(self).inline_read_tickets[i];
                    (k.timeline as usize) < final(ovf)@.len() && final(ovf)@[k.timeline as int]
                        >= k.seq
                },
    {
        let mut i: usize = 0;
        while i < 4
            invariant
                i <= 4,
                timelines.bounds_ok(),
                self.valid_tickets(timelines),
                *self == *old(self),
                Self::overflow_bounded(ovf@, timelines),
                forall|j: int|
                    0 <= j < i && #[trigger] self.inline_read_tickets[j] != Ticket::NONE ==> {
                        let k = self.inline_read_tickets[j];
                        (k.timeline as usize) < ovf@.len() && ovf@[k.timeline as int] >= k.seq
                    },
            decreases 4 - i,
        {
            Self::insert_overflow_ticket(ovf, timelines, self.inline_read_tickets[i]);
            i += 1;
        }
        let prev_flags = self.flags;
        self.flags = prev_flags | FLAG_READ_OVERFLOW;
        assert(((prev_flags | FLAG_READ_OVERFLOW) & FLAG_READ_OVERFLOW) != 0) by (bit_vector);
    }

    fn find_inline_read_slot(
        &mut self,
        ovf: &mut Vec<u64>,
        timelines: &TimelineTable,
        k: Ticket,
        Ghost(id): Ghost<InstanceId>,
        Ghost(node): Ghost<NodeId>,
        Tracked(ledger): Tracked<&KnowledgeLedger>,
    ) -> (done: Option<usize>)
        requires
            timelines.well_formed(id, node, ledger),
            timelines.bounds_ok(),
            timelines.valid_ticket(k),
            k != Ticket::NONE,
            !old(self).overflow(),
            old(self).valid_tickets(timelines),
            Self::overflow_bounded(old(ovf)@, timelines),
        ensures
            final(ovf)@ == old(ovf)@,
            !final(self).overflow(),
            final(self).state == old(self).state && final(self).arena == old(self).arena
                && final(self).tier == old(self).tier && final(self).tenant == old(self).tenant
                && final(self).key == old(self).key && final(self).version == old(self).version
                && final(self).generation == old(self).generation && final(self).active_local_pins
                == old(self).active_local_pins && final(self).active_fenced_leases == old(
                self,
            ).active_fenced_leases && final(self).last_write_ticket == old(self).last_write_ticket,
            final(self).valid_tickets(timelines),
            match done {
                None => {
                    &&& forall|e: TransferEvent|
                        old(self).read_tickets_cover(old(ovf)@, timelines, e) ==> ledger.citations(
                            node,
                        ).contains(e) || #[trigger] final(self).read_tickets_cover(
                            final(ovf)@,
                            timelines,
                            e,
                        )
                    &&& forall|e: TransferEvent|
                        timelines.ticket_covers(k, e) ==> #[trigger] final(self).read_tickets_cover(
                            final(ovf)@,
                            timelines,
                            e,
                        )
                },
                Some(idx) => {
                    &&& *final(self) == *old(self)
                    &&& idx <= 4
                    &&& idx < 4 ==> (old(self).inline_read_tickets[idx as int] == Ticket::NONE
                        || timelines.retired(old(self).inline_read_tickets[idx as int]))
                },
            },
    {
        let mut slot_idx: usize = 4;
        let mut i: usize = 0;
        while i < 4
            invariant
                i <= 4,
                slot_idx <= 4,
                timelines.well_formed(id, node, ledger),
                timelines.bounds_ok(),
                timelines.valid_ticket(k),
                k != Ticket::NONE,
                !self.overflow(),
                *self == *old(self),
                self.valid_tickets(timelines),
                Self::overflow_bounded(ovf@, timelines),
                ovf@ == old(ovf)@,
                slot_idx < 4 ==> (self.inline_read_tickets[slot_idx as int] == Ticket::NONE
                    || timelines.retired(self.inline_read_tickets[slot_idx as int])),
            decreases 4 - i,
        {
            let cur = self.inline_read_tickets[i];
            if cur.is_some() && cur.timeline == k.timeline {
                if k.seq > cur.seq {
                    self.inline_read_tickets[i] = k;
                }
                proof {
                    self.lemma_inline_replace_covers(
                        old(self),
                        ovf@,
                        timelines,
                        k,
                        i as int,
                        id,
                        node,
                        ledger,
                    );
                }
                return None;
            }
            if slot_idx == 4 && timelines.is_retired(cur) {
                slot_idx = i;
            }
            i += 1;
        }
        Some(slot_idx)
    }

    /// Record a read ticket losslessly, preserving all unretired inline/overflow reads.
    pub fn record_read_ticket(
        &mut self,
        ovf: &mut Vec<u64>,
        timelines: &TimelineTable,
        k: Ticket,
        Ghost(id): Ghost<InstanceId>,
        Ghost(node): Ghost<NodeId>,
        Tracked(ledger): Tracked<&KnowledgeLedger>,
    )
        requires
            timelines.well_formed(id, node, ledger),
            timelines.valid_ticket(k),
            old(self).valid_tickets(timelines),
            Self::overflow_bounded(old(ovf)@, timelines),
        ensures
            final(self).state == old(self).state && final(self).arena == old(self).arena
                && final(self).tier == old(self).tier && final(self).tenant == old(self).tenant
                && final(self).key == old(self).key && final(self).version == old(self).version
                && final(self).generation == old(self).generation && final(self).active_local_pins
                == old(self).active_local_pins && final(self).active_fenced_leases == old(
                self,
            ).active_fenced_leases && final(self).last_write_ticket == old(self).last_write_ticket,
            final(self).valid_tickets(timelines),
            Self::overflow_bounded(final(ovf)@, timelines),
            forall|e: TransferEvent|
                old(self).read_tickets_cover(old(ovf)@, timelines, e) ==> ledger.citations(
                    node,
                ).contains(e) || #[trigger] final(self).read_tickets_cover(
                    final(ovf)@,
                    timelines,
                    e,
                ),
            k != Ticket::NONE ==> forall|e: TransferEvent|
                timelines.ticket_covers(k, e) ==> #[trigger] final(self).read_tickets_cover(
                    final(ovf)@,
                    timelines,
                    e,
                ),
    {
        proof {
            timelines.lemma_well_formed_bounds(id, node, ledger);
        }
        if k.is_none() {
            return;
        }
        if (self.flags & FLAG_READ_OVERFLOW) != 0 {
            Self::insert_overflow_ticket(ovf, timelines, k);
            proof {
                self.lemma_overflow_insert_covers(old(ovf)@, ovf@, timelines, k, node, ledger);
            }
            return;
        }
        let slot_idx = match self.find_inline_read_slot(
            ovf,
            timelines,
            k,
            Ghost(id),
            Ghost(node),
            Tracked(ledger),
        ) {
            None => return,
            Some(idx) => idx,
        };
        if slot_idx < 4 {
            self.inline_read_tickets[slot_idx] = k;
            proof {
                self.lemma_inline_replace_covers(
                    old(self),
                    ovf@,
                    timelines,
                    k,
                    slot_idx as int,
                    id,
                    node,
                    ledger,
                );
            }
        } else {
            self.promote_to_overflow(ovf, timelines);
            Self::insert_overflow_ticket(ovf, timelines, k);
            proof {
                self.lemma_promote_covers(old(self), ovf@, timelines, k);
            }
        }
    }

    proof fn lemma_overflow_insert_covers(
        &self,
        old_ovf: Seq<u64>,
        new_ovf: Seq<u64>,
        timelines: &TimelineTable,
        k: Ticket,
        node: NodeId,
        ledger: &KnowledgeLedger,
    )
        requires
            self.overflow(),
            k != Ticket::NONE,
            new_ovf.len() >= old_ovf.len(),
            forall|t: int| 0 <= t < old_ovf.len() ==> #[trigger] new_ovf[t] >= old_ovf[t],
            (k.timeline as usize) < new_ovf.len() && new_ovf[k.timeline as int] >= k.seq,
        ensures
            forall|e: TransferEvent|
                self.read_tickets_cover(old_ovf, timelines, e) ==> ledger.citations(node).contains(
                    e,
                ) || #[trigger] self.read_tickets_cover(new_ovf, timelines, e),
            forall|e: TransferEvent|
                timelines.ticket_covers(k, e) ==> #[trigger] self.read_tickets_cover(
                    new_ovf,
                    timelines,
                    e,
                ),
    {
        assert forall|e: TransferEvent|
            self.read_tickets_cover(old_ovf, timelines, e) implies ledger.citations(node).contains(
            e,
        ) || #[trigger] self.read_tickets_cover(new_ovf, timelines, e) by {
            let t = choose|t: int|
                0 <= t < old_ovf.len() && #[trigger] old_ovf[t] > 0 && timelines.ticket_covers(
                    Ticket { timeline: t as u16, seq: old_ovf[t] },
                    e,
                );
            let s = choose|s: u64|
                1 <= s <= old_ovf[t] && #[trigger] timelines.event_at_spec(t as u16, s) == e;
            let tk = Ticket { timeline: t as u16, seq: new_ovf[t] };
            assert(new_ovf[t] >= old_ovf[t]);
            assert(1 <= s <= tk.seq && timelines.event_at_spec(tk.timeline, s) == e && tk
                != Ticket::NONE);
            assert(timelines.ticket_covers(tk, e));
        }
        assert forall|e: TransferEvent|
            timelines.ticket_covers(k, e) implies #[trigger] self.read_tickets_cover(
            new_ovf,
            timelines,
            e,
        ) by {
            let s = choose|s: u64|
                1 <= s <= k.seq && #[trigger] timelines.event_at_spec(k.timeline, s) == e;
            let t = k.timeline as int;
            let tk = Ticket { timeline: t as u16, seq: new_ovf[t] };
            assert(new_ovf[t] >= k.seq && 1 <= s <= tk.seq && tk.timeline == k.timeline && tk
                != Ticket::NONE);
            assert(timelines.ticket_covers(tk, e));
        }
    }

    proof fn lemma_inline_replace_covers(
        &self,
        before: &Self,
        ovf: Seq<u64>,
        timelines: &TimelineTable,
        k: Ticket,
        idx: int,
        id: InstanceId,
        node: NodeId,
        ledger: &KnowledgeLedger,
    )
        requires
            timelines.well_formed(id, node, ledger),
            !before.overflow(),
            !self.overflow(),
            before.valid_tickets(timelines),
            timelines.valid_ticket(k),
            k != Ticket::NONE,
            0 <= idx < 4,
            forall|j: int|
                0 <= j < 4 && j != idx ==> self.inline_read_tickets[j]
                    == before.inline_read_tickets[j],
            self.inline_read_tickets[idx].timeline == k.timeline,
            self.inline_read_tickets[idx].seq >= k.seq,
            self.inline_read_tickets[idx] != Ticket::NONE,
            (before.inline_read_tickets[idx] == Ticket::NONE || timelines.retired(
                before.inline_read_tickets[idx],
            ) || (before.inline_read_tickets[idx].timeline == k.timeline
                && self.inline_read_tickets[idx].seq >= before.inline_read_tickets[idx].seq)),
        ensures
            forall|e: TransferEvent|
                before.read_tickets_cover(ovf, timelines, e) ==> ledger.citations(node).contains(e)
                    || #[trigger] self.read_tickets_cover(ovf, timelines, e),
            forall|e: TransferEvent|
                timelines.ticket_covers(k, e) ==> #[trigger] self.read_tickets_cover(
                    ovf,
                    timelines,
                    e,
                ),
    {
        assert forall|e: TransferEvent|
            before.read_tickets_cover(ovf, timelines, e) implies ledger.citations(node).contains(e)
            || #[trigger] self.read_tickets_cover(ovf, timelines, e) by {
            let j = choose|j: int|
                0 <= j < 4 && #[trigger] before.inline_read_tickets[j] != Ticket::NONE
                    && timelines.ticket_covers(before.inline_read_tickets[j], e);
            if j != idx {
                assert(self.inline_read_tickets[j] == before.inline_read_tickets[j]);
            } else if timelines.retired(before.inline_read_tickets[idx]) {
                timelines.lemma_retired_ticket_covers_known(
                    id,
                    node,
                    ledger,
                    before.inline_read_tickets[idx],
                    e,
                );
            } else {
                let s = choose|s: u64|
                    1 <= s <= before.inline_read_tickets[idx].seq
                        && #[trigger] timelines.event_at_spec(
                        before.inline_read_tickets[idx].timeline,
                        s,
                    ) == e;
                assert(timelines.ticket_covers(self.inline_read_tickets[idx], e));
            }
        }
        assert forall|e: TransferEvent|
            timelines.ticket_covers(k, e) implies #[trigger] self.read_tickets_cover(
            ovf,
            timelines,
            e,
        ) by {
            let s = choose|s: u64|
                1 <= s <= k.seq && #[trigger] timelines.event_at_spec(k.timeline, s) == e;
            assert(timelines.ticket_covers(self.inline_read_tickets[idx], e));
        }
    }

    proof fn lemma_promote_covers(
        &self,
        before: &Self,
        ovf: Seq<u64>,
        timelines: &TimelineTable,
        k: Ticket,
    )
        requires
            !before.overflow(),
            self.overflow(),
            k != Ticket::NONE,
            (k.timeline as usize) < ovf.len() && ovf[k.timeline as int] >= k.seq,
            forall|j: int|
                0 <= j < 4 && #[trigger] before.inline_read_tickets[j] != Ticket::NONE ==> {
                    let t = before.inline_read_tickets[j];
                    (t.timeline as usize) < ovf.len() && ovf[t.timeline as int] >= t.seq
                },
        ensures
            forall|e: TransferEvent|
                before.read_tickets_cover(ovf, timelines, e) ==> #[trigger] self.read_tickets_cover(
                    ovf,
                    timelines,
                    e,
                ),
            forall|e: TransferEvent|
                timelines.ticket_covers(k, e) ==> #[trigger] self.read_tickets_cover(
                    ovf,
                    timelines,
                    e,
                ),
    {
        assert forall|e: TransferEvent|
            before.read_tickets_cover(ovf, timelines, e) implies #[trigger] self.read_tickets_cover(
            ovf,
            timelines,
            e,
        ) by {
            let j = choose|j: int|
                0 <= j < 4 && #[trigger] before.inline_read_tickets[j] != Ticket::NONE
                    && timelines.ticket_covers(before.inline_read_tickets[j], e);
            let tk = before.inline_read_tickets[j];
            let s = choose|s: u64|
                1 <= s <= tk.seq && #[trigger] timelines.event_at_spec(tk.timeline, s) == e;
            let t = tk.timeline as int;
            let ovf_tk = Ticket { timeline: t as u16, seq: ovf[t] };
            assert(ovf[t] >= tk.seq);
            assert(1 <= s <= ovf_tk.seq);
            assert(ovf_tk.timeline == tk.timeline);
            assert(timelines.event_at_spec(ovf_tk.timeline, s) == e);
            assert(ovf_tk != Ticket::NONE);
            assert(timelines.ticket_covers(ovf_tk, e));
        }
        assert forall|e: TransferEvent|
            timelines.ticket_covers(k, e) implies #[trigger] self.read_tickets_cover(
            ovf,
            timelines,
            e,
        ) by {
            let s = choose|s: u64|
                1 <= s <= k.seq && #[trigger] timelines.event_at_spec(k.timeline, s) == e;
            let t = k.timeline as int;
            let ovf_tk = Ticket { timeline: t as u16, seq: ovf[t] };
            assert(ovf[t] >= k.seq);
            assert(1 <= s <= ovf_tk.seq);
            assert(ovf_tk.timeline == k.timeline);
            assert(timelines.event_at_spec(ovf_tk.timeline, s) == e);
            assert(ovf_tk != Ticket::NONE);
            assert(timelines.ticket_covers(ovf_tk, e));
        }
    }
}

// ---------------------------------------------------------------------------
// Per-Slot Invariant & Observed Reclamation / Ordered Handoff Theorems
// ---------------------------------------------------------------------------
pub open spec fn slot_frontier_accounted(
    meta: SlotMeta,
    ovf: Seq<u64>,
    g: SlotGhost,
    timelines: &TimelineTable,
    node: NodeId,
    ledger: &KnowledgeLedger,
) -> bool {
    let base = slot_base_frontier(g.token.value());
    &&& match base.last_writer {
        None => true,
        Some(w) => ledger.citations(node).contains(w) || (meta.last_write_ticket != Ticket::NONE
            && timelines.ticket_covers(meta.last_write_ticket, w)),
    }
    &&& forall|r: TransferEvent| #[trigger]
        base.readers.contains(r) ==> ledger.citations(node).contains(r) || meta.read_tickets_cover(
            ovf,
            timelines,
            r,
        )
}

pub open spec fn slot_shares_match(meta: SlotMeta, g: SlotGhost) -> bool {
    &&& g.active_pin_shares.len() == meta.active_local_pins
    &&& g.active_fenced_shares.len() == meta.active_fenced_leases
    &&& g.active_pin_shares.disjoint(g.active_fenced_shares)
    &&& if meta.active_local_pins == 0 && meta.active_fenced_leases == 0 {
        g.token.value() is Owned
    } else {
        g.token.value() is Lent && g.token.value()->Lent_shares == set_to_iset(
            g.active_pin_shares.union(g.active_fenced_shares),
        )
    }
}

pub open spec fn slot_provenance_ok(
    meta: SlotMeta,
    g: SlotGhost,
    ver_id: InstanceId,
    node: NodeId,
    timelines: &TimelineTable,
    ledger: &KnowledgeLedger,
) -> bool {
    &&& (meta.state == STATE_EMPTY ==> meta.active_local_pins == 0 && meta.active_fenced_leases
        == 0)
    &&& (meta.state == STATE_MUTABLE ==> meta.active_local_pins == 0 && meta.active_fenced_leases
        == 0)
    &&& (meta.state == STATE_SEALING ==> {
        &&& meta.key.tenant == meta.tenant
        &&& meta.key.arena == meta.arena
        &&& g.pending_write matches Some(pw) && pw.certificate.slot == g.slot_ref && pw.pending(
            *ledger,
            node,
        ) && (meta.last_write_ticket == Ticket::NONE ==> ledger.citations(node).contains(pw.writer))
            && (meta.last_write_ticket != Ticket::NONE ==> timelines.event_at_spec(
            meta.last_write_ticket.timeline,
            meta.last_write_ticket.seq,
        ) == pw.writer)
    })
    &&& (meta.state == STATE_PUBLISHED ==> {
        &&& meta.key.tenant == meta.tenant
        &&& meta.key.arena == meta.arena
        &&& meta.version != VersionId::NONE
        &&& g.cert matches Some(c) && c.slot == g.slot_ref && replica_valid(*ledger, node, c)
        &&& g.version_binding matches Some(vb) && vb.instance_id() == ver_id && vb.key()
            == meta.version && vb.value() == g.cert.unwrap().bytes
    })
}

pub open spec fn slot_well_formed(
    meta: SlotMeta,
    ovf: Seq<u64>,
    g: SlotGhost,
    id: InstanceId,
    ver_id: InstanceId,
    node: NodeId,
    timelines: &TimelineTable,
    ledger: &KnowledgeLedger,
) -> bool {
    &&& meta.state <= STATE_DRAINING
    &&& meta.generation >= 1
    &&& g.slot_ref.is_full()
    &&& g.token.well_formed()
    &&& g.token.instance_id() == id
    &&& g.token.loc() == g.slot_ref.loc
    &&& slot_shares_match(meta, g)
    &&& meta.valid_tickets(timelines)
    &&& SlotMeta::overflow_bounded(ovf, timelines)
    &&& slot_frontier_accounted(meta, ovf, g, timelines, node, ledger)
    &&& slot_provenance_ok(meta, g, ver_id, node, timelines, ledger)
}

/// Observed Reclamation theorem: a reclaimable slot is `Owned` and its entire
/// frontier (`last_writer` and all `readers`) is already known complete by `node`.
pub proof fn lemma_reclaimable_admits_write(
    meta: SlotMeta,
    ovf: Seq<u64>,
    g: SlotGhost,
    id: InstanceId,
    ver_id: InstanceId,
    node: NodeId,
    timelines: &TimelineTable,
    ledger: &KnowledgeLedger,
)
    requires
        timelines.well_formed(id, node, ledger),
        slot_well_formed(meta, ovf, g, id, ver_id, node, timelines, ledger),
        meta.reclaimable(ovf, timelines),
    ensures
        g.token.value() is Owned,
        ordered_or_absent(g.token.value()->Owned_0.last_writer, ledger.citations(node)),
        g.token.value()->Owned_0.readers.subset_of(ledger.citations(node)),
{
    broadcast use vstd::iset::group_iset_lemmas;

    let fr = g.token.value()->Owned_0;
    if let Some(w) = fr.last_writer {
        if !ledger.citations(node).contains(w) {
            timelines.lemma_retired_ticket_covers_known(
                id,
                node,
                ledger,
                meta.last_write_ticket,
                w,
            );
        }
    }
    assert forall|r: TransferEvent| #[trigger] fr.readers.contains(r) implies ledger.citations(
        node,
    ).contains(r) by {
        if !ledger.citations(node).contains(r) {
            if meta.overflow() {
                let t = choose|t: int|
                    0 <= t < ovf.len() && #[trigger] ovf[t] > 0 && timelines.ticket_covers(
                        Ticket { timeline: t as u16, seq: ovf[t] },
                        r,
                    );
                let tk = Ticket { timeline: t as u16, seq: ovf[t] };
                assert(timelines.valid_ticket(tk));
                assert(timelines.retired(tk));
                timelines.lemma_retired_ticket_covers_known(id, node, ledger, tk, r);
            } else {
                let i = choose|i: int|
                    0 <= i < 4 && #[trigger] meta.inline_read_tickets[i] != Ticket::NONE
                        && timelines.ticket_covers(meta.inline_read_tickets[i], r);
                timelines.lemma_retired_ticket_covers_known(
                    id,
                    node,
                    ledger,
                    meta.inline_read_tickets[i],
                    r,
                );
            }
        }
    }
}

/// Ordered Handoff theorem: an eligible slot with `!overflow` is `Owned` and its
/// frontier is ordered before `after ∪ citations` for the same FIFO timeline.
pub proof fn lemma_ordered_handoff_admits_write(
    meta: SlotMeta,
    ovf: Seq<u64>,
    g: SlotGhost,
    id: InstanceId,
    ver_id: InstanceId,
    node: NodeId,
    timelines: &TimelineTable,
    ledger: &KnowledgeLedger,
    target_tl: u16,
    after: ISet<TransferEvent>,
)
    requires
        timelines.well_formed(id, node, ledger),
        slot_well_formed(meta, ovf, g, id, ver_id, node, timelines, ledger),
        meta.ordered_handoff_eligible(timelines, target_tl),
        timelines.prefix_in(target_tl, (timelines.next_seq_spec(target_tl) - 1) as u64, after),
    ensures
        g.token.value() is Owned,
        ordered_or_absent(
            g.token.value()->Owned_0.last_writer,
            after.union(ledger.citations(node)),
        ),
        g.token.value()->Owned_0.readers.subset_of(after.union(ledger.citations(node))),
{
    broadcast use vstd::iset::group_iset_lemmas;

    let ordered = after.union(ledger.citations(node));
    let fr = g.token.value()->Owned_0;
    if let Some(w) = fr.last_writer {
        if !ledger.citations(node).contains(w) {
            let lw = meta.last_write_ticket;
            if timelines.retired(lw) {
                timelines.lemma_retired_ticket_covers_known(id, node, ledger, lw, w);
            } else {
                let s = choose|s: u64|
                    1 <= s <= lw.seq && #[trigger] timelines.event_at_spec(lw.timeline, s) == w;
                assert(after.contains(w));
            }
        }
    }
    assert forall|r: TransferEvent| #[trigger] fr.readers.contains(r) implies ordered.contains(
        r,
    ) by {
        if !ledger.citations(node).contains(r) {
            let i = choose|i: int|
                0 <= i < 4 && #[trigger] meta.inline_read_tickets[i] != Ticket::NONE
                    && timelines.ticket_covers(meta.inline_read_tickets[i], r);
            let tk = meta.inline_read_tickets[i];
            if timelines.retired(tk) {
                timelines.lemma_retired_ticket_covers_known(id, node, ledger, tk, r);
            } else {
                let s = choose|s: u64|
                    1 <= s <= tk.seq && #[trigger] timelines.event_at_spec(tk.timeline, s) == r;
                assert(after.contains(r));
            }
        }
    }
}

// ---------------------------------------------------------------------------
// HistoryTokens Lend / GiveBack / Revoke Helpers
// ---------------------------------------------------------------------------
pub(crate) proof fn lend_one_share(
    tracked inst: &HistoryTokens::Instance<TransferDomain>,
    tracked tok: SlotToken,
    tracked fresh: UnusedShare,
    existing_shares: Set<TransferShare>,
) -> (tracked out: (Tracked<SlotToken>, Tracked<ShareLease>))
    requires
        tok.well_formed(),
        tok.instance_id() == inst.id(),
        fresh.instance_id() == inst.id(),
        if existing_shares.len() == 0 {
            tok.value() is Owned
        } else {
            tok.value() is Lent && tok.value()->Lent_shares == set_to_iset(existing_shares)
        },
        !existing_shares.contains(fresh.element()),
    ensures
        out.0@.well_formed(),
        out.0@.instance_id() == inst.id(),
        out.0@.loc() == tok.loc(),
        out.0@.value() is Lent,
        slot_base_frontier(out.0@.value()) == slot_base_frontier(tok.value()),
        out.0@.value()->Lent_shares == set_to_iset(existing_shares.insert(fresh.element())),
        out.1@.well_formed(),
        out.1@.instance_id() == inst.id(),
        out.1@.loc() == tok.loc(),
        out.1@.share() == fresh.element(),
        out.1@.frontier() == (Frontier {
            last_writer: slot_base_frontier(tok.value()).last_writer,
            readers: ISet::empty(),
        }),
{
    broadcast use
        vstd::imap::group_imap_lemmas,
        vstd::iset::group_iset_lemmas,
        vstd::set::group_set_lemmas,
    ;

    let loc = tok.loc();
    let share = fresh.element();
    let ids = ISet::empty().insert(share);
    let tracked mut fresh_set = UnusedShareSet::empty(inst.id());
    fresh_set.insert(fresh);
    assert(fresh_set.set() =~= ids);
    assert(ids.contains(share));
    let tracked region = tok.into_singleton_map();
    if existing_shares.len() == 0 {
        let fr = slot_base_frontier(tok.value());
        let frontiers = IMap::empty().insert(loc, fr);
        assert(region.map() =~= vericache_tokens::tracked::owned_slots(frontiers));
        let tracked (Tracked(out_reg), Tracked(out_sh)) = inst.lend(
            frontiers,
            ids,
            fresh_set,
            region,
        );
        assert(out_reg.dom() =~= ISet::empty().insert(loc));
        assert(out_sh.dom() =~= ISet::empty().insert((loc, share)));
        assert(existing_shares =~= Set::empty());
        assert(ids =~= set_to_iset(existing_shares.insert(share)));
        (
            Tracked(SlotToken::from_singleton_map(loc, out_reg)),
            Tracked(ShareLease::from_singleton_map(loc, share, out_sh)),
        )
    } else {
        let lent_map = IMap::empty().insert(loc, tok.value());
        assert(region.map() =~= lent_map);
        let tracked (Tracked(out_reg), Tracked(out_sh)) = inst.lend_more(
            lent_map,
            ids,
            fresh_set,
            region,
        );
        assert(out_reg.dom() =~= ISet::empty().insert(loc));
        assert(out_sh.dom() =~= ISet::empty().insert((loc, share)));
        assert(set_to_iset(existing_shares).union(ids) =~= set_to_iset(
            existing_shares.insert(share),
        ));
        (
            Tracked(SlotToken::from_singleton_map(loc, out_reg)),
            Tracked(ShareLease::from_singleton_map(loc, share, out_sh)),
        )
    }
}

pub(crate) proof fn give_back_one_share(
    tracked inst: &HistoryTokens::Instance<TransferDomain>,
    tracked tok: SlotToken,
    tracked lease: ShareLease,
    existing_shares: Set<TransferShare>,
) -> (tracked out: SlotToken)
    requires
        tok.well_formed(),
        tok.instance_id() == inst.id(),
        lease.well_formed(),
        lease.instance_id() == inst.id(),
        lease.loc() == tok.loc(),
        existing_shares.contains(lease.share()),
        tok.value() is Lent,
        tok.value()->Lent_shares == set_to_iset(existing_shares),
    ensures
        out.well_formed(),
        out.instance_id() == inst.id(),
        out.loc() == tok.loc(),
        slot_base_frontier(out.value()).last_writer == slot_base_frontier(tok.value()).last_writer,
        slot_base_frontier(out.value()).readers == slot_base_frontier(tok.value()).readers.union(
            lease.frontier().readers,
        ),
        if existing_shares.len() == 1 {
            out.value() is Owned
        } else {
            out.value() is Lent && out.value()->Lent_shares == set_to_iset(
                existing_shares.remove(lease.share()),
            )
        },
{
    broadcast use
        vstd::imap::group_imap_lemmas,
        vstd::iset::group_iset_lemmas,
        vstd::set::group_set_lemmas,
    ;

    let loc = tok.loc();
    let share = lease.share();
    let lent_map = IMap::empty().insert(loc, tok.value());
    let ret_map = IMap::empty().insert((loc, share), lease.frontier());
    let tracked region = tok.into_singleton_map();
    let tracked sh_map = lease.into_singleton_map();
    assert(region.map() =~= lent_map);
    assert(sh_map.map() =~= ret_map);
    assert(ret_map.dom() =~= vericache_tokens::tracked::share_keys::<TransferDomain>(
        lent_map.dom(),
        share,
    ));
    let tracked out_reg = inst.give_back(lent_map, share, ret_map, region, sh_map);
    lemma_set_to_iset_remove(existing_shares, share);
    assert(out_reg.dom() =~= ISet::empty().insert(loc));
    SlotToken::from_singleton_map(loc, out_reg)
}

pub(crate) proof fn revoke_one_share(
    tracked inst: &HistoryTokens::Instance<TransferDomain>,
    tracked tok: SlotToken,
    tracked _fence_right: FenceRight,
    tracked unused_fence: UnusedEvent,
    existing_shares: Set<TransferShare>,
    tracked ledger: &mut KnowledgeLedger,
    tracked fence_knows: Knows,
    node: NodeId,
) -> (tracked out: SlotToken)
    requires
        tok.well_formed(),
        tok.instance_id() == inst.id(),
        _fence_right.instance_id() == inst.id(),
        _fence_right.loc() == tok.loc(),
        unused_fence.instance_id() == inst.id(),
        fence_knows.instance_id() == inst.id(),
        fence_knows.set().contains((node, unused_fence.element())),
        old(ledger).valid(inst.id(), node),
        existing_shares.contains(_fence_right.share()),
        tok.value() is Lent,
        tok.value()->Lent_shares == set_to_iset(existing_shares),
    ensures
        out.well_formed(),
        out.instance_id() == inst.id(),
        out.loc() == tok.loc(),
        slot_base_frontier(out.value()).last_writer == slot_base_frontier(tok.value()).last_writer,
        slot_base_frontier(out.value()).readers == slot_base_frontier(tok.value()).readers.insert(
            unused_fence.element(),
        ),
        if existing_shares.len() == 1 {
            out.value() is Owned
        } else {
            out.value() is Lent && out.value()->Lent_shares == set_to_iset(
                existing_shares.remove(_fence_right.share()),
            )
        },
        final(ledger).valid(inst.id(), node),
        final(ledger).extends(*old(ledger)),
        final(ledger).citations(node).contains(unused_fence.element()),
        final(ledger).revoked.dom().contains((tok.loc(), _fence_right.share())),
        final(ledger).revoked.map()[(tok.loc(), _fence_right.share())] == unused_fence.element(),
        forall|e: TransferEvent| #[trigger]
            final(ledger).submitted.dom().contains(e) && !old(ledger).submitted.dom().contains(e)
                ==> final(ledger).submitted.map()[e].access.writes == ISet::<SlotLoc>::empty(),
{
    broadcast use
        vstd::imap::group_imap_lemmas,
        vstd::iset::group_iset_lemmas,
        vstd::set::group_set_lemmas,
    ;

    let loc = tok.loc();
    let share = _fence_right.share();
    let fence_ev = unused_fence.element();
    let lent_map = IMap::empty().insert(loc, tok.value());
    let tracked region = tok.into_singleton_map();
    assert(region.map() =~= lent_map);
    let tracked (Tracked(sub_tok), Tracked(rev_map), Tracked(out_reg)) = inst.revoke_read_share(
        lent_map,
        share,
        fence_ev,
        unused_fence,
        region,
    );
    let ghost l0 = *ledger;
    ledger.record_submitted(sub_tok);
    let ghost l1 = *ledger;
    ledger.record_revoked_map(rev_map);
    let ghost l2 = *ledger;
    ledger.record_knows(fence_knows);
    KnowledgeLedger::lemma_extends_trans(l0, l1, l2);
    KnowledgeLedger::lemma_extends_trans(l0, l2, *ledger);
    lemma_set_to_iset_remove(existing_shares, share);
    assert(out_reg.dom() =~= ISet::empty().insert(loc));
    assert(slot_base_frontier(tok.value()).readers.union(ISet::empty().insert(fence_ev))
        =~= slot_base_frontier(tok.value()).readers.insert(fence_ev));
    assert(rev_map.dom().contains((loc, share)));
    SlotToken::from_singleton_map(loc, out_reg)
}

// ---------------------------------------------------------------------------
// SlotTable
// ---------------------------------------------------------------------------
pub struct SlotTable {
    metas: Vec<SlotMeta>,
    overflow: Vec<Vec<u64>>,
    frame_indices: Vec<u32>,
    ghosts: Tracked<Map<nat, SlotGhost>>,
}

impl SlotTable {
    pub closed spec fn len_spec(&self) -> nat {
        self.metas@.len()
    }

    pub open spec fn valid_slot_id(&self, id: SlotId) -> bool {
        (id.0 as nat) < self.len_spec()
    }

    pub closed spec fn meta_spec(&self, id: SlotId) -> SlotMeta {
        self.metas@[id.0 as int]
    }

    pub closed spec fn overflow_spec(&self, id: SlotId) -> Seq<u64> {
        self.overflow@[id.0 as int]@
    }

    pub closed spec fn frame_index_spec(&self, id: SlotId) -> u32 {
        self.frame_indices@[id.0 as int]
    }

    pub closed spec fn ghost_spec(&self, id: SlotId) -> SlotGhost {
        self.ghosts@[id.0 as nat]
    }

    pub open spec fn slot_ref_spec(&self, id: SlotId) -> SlotRef {
        self.ghost_spec(id).slot_ref
    }

    pub open spec fn slot_loc_spec(&self, id: SlotId) -> SlotLoc {
        self.slot_ref_spec(id).loc
    }

    pub open spec fn has_loc(&self, loc: SlotLoc) -> bool {
        exists|i: u32|
            (i as nat) < self.len_spec() && #[trigger] self.slot_loc_spec(SlotId(i)) == loc
    }

    pub open spec fn unchanged_except(&self, before: &Self, sid: SlotId) -> bool {
        &&& self.len_spec() == before.len_spec()
        &&& self.valid_slot_id(sid)
        &&& self.meta_spec(sid).arena == before.meta_spec(sid).arena
        &&& self.meta_spec(sid).tier == before.meta_spec(sid).tier
        &&& self.slot_ref_spec(sid) == before.slot_ref_spec(sid)
        &&& forall|s: SlotId|
            #![trigger self.meta_spec(s)]
            #![trigger self.ghost_spec(s)]
            #![trigger before.meta_spec(s)]
            #![trigger before.ghost_spec(s)]
            self.valid_slot_id(s) && s != sid ==> self.meta_spec(s) == before.meta_spec(s)
                && self.ghost_spec(s) == before.ghost_spec(s)
    }

    pub open spec fn shares_unchanged_at(&self, before: &Self, sid: SlotId) -> bool {
        &&& self.ghost_spec(sid).active_pin_shares == before.ghost_spec(sid).active_pin_shares
        &&& self.ghost_spec(sid).active_fenced_shares == before.ghost_spec(sid).active_fenced_shares
    }

    pub open spec fn catalog_fields_unchanged_at(&self, before: &Self, sid: SlotId) -> bool {
        &&& self.meta_spec(sid).state == before.meta_spec(sid).state
        &&& self.meta_spec(sid).tenant == before.meta_spec(sid).tenant
        &&& self.meta_spec(sid).arena == before.meta_spec(sid).arena
        &&& self.meta_spec(sid).tier == before.meta_spec(sid).tier
        &&& self.meta_spec(sid).key == before.meta_spec(sid).key
    }

    pub closed spec fn well_formed(
        &self,
        id: InstanceId,
        ver_id: InstanceId,
        node: NodeId,
        timelines: &TimelineTable,
        ledger: &KnowledgeLedger,
    ) -> bool {
        &&& self.metas@.len() <= MAX_SLOTS
        &&& self.overflow@.len() == self.metas@.len()
        &&& self.frame_indices@.len() == self.metas@.len()
        &&& forall|i: nat| i < self.metas@.len() <==> #[trigger] self.ghosts@.contains_key(i)
        &&& forall|i: int|
            #![trigger self.metas@[i]]
            #![trigger self.overflow@[i]]
            #![trigger self.ghosts@[i as nat]]
            0 <= i < self.metas@.len() ==> slot_well_formed(
                self.metas@[i],
                self.overflow@[i]@,
                self.ghosts@[i as nat],
                id,
                ver_id,
                node,
                timelines,
                ledger,
            )
        &&& forall|i: nat, j: nat|
            i < self.metas@.len() && j < self.metas@.len() && i != j
                ==> #[trigger] self.ghosts@[i].slot_ref.loc
                != #[trigger] self.ghosts@[j].slot_ref.loc
    }

    pub fn new() -> (r: Self)
        ensures
            r.len_spec() == 0,
            forall|
                id: InstanceId,
                ver_id: InstanceId,
                node: NodeId,
                t: &TimelineTable,
                l: &KnowledgeLedger,
            | #[trigger]
                r.well_formed(id, ver_id, node, t, l),
    {
        Self {
            metas: Vec::new(),
            overflow: Vec::new(),
            frame_indices: Vec::new(),
            ghosts: Tracked(Map::tracked_empty()),
        }
    }

    pub fn slot_count(&self) -> (n: usize)
        ensures
            n as nat == self.len_spec(),
    {
        self.metas.len()
    }

    pub fn slot_meta(&self, slot: SlotId) -> (r: Result<SlotMeta, MonitorError>)
        ensures
            match r {
                Ok(m) => self.valid_slot_id(slot) && m == self.meta_spec(slot),
                Err(_) => !self.valid_slot_id(slot),
            },
    {
        let idx = slot.0 as usize;
        if idx >= self.metas.len() {
            return Err(MonitorError::InvalidSlot);
        }
        Ok(self.metas[idx])
    }

    pub fn slot_state(&self, slot: SlotId) -> (r: Result<SlotState, MonitorError>)
        requires
            forall|
                id: InstanceId,
                ver_id: InstanceId,
                node: NodeId,
                t: &TimelineTable,
                l: &KnowledgeLedger,
            |
                self.well_formed(id, ver_id, node, t, l) ==> true,
        ensures
            match r {
                Ok(st) => self.valid_slot_id(slot) && st.to_u8_spec() == self.meta_spec(slot).state,
                Err(_) => !self.valid_slot_id(slot) || self.meta_spec(slot).state > STATE_DRAINING,
            },
    {
        let idx = slot.0 as usize;
        if idx >= self.metas.len() {
            return Err(MonitorError::InvalidSlot);
        }
        match SlotState::from_u8(self.metas[idx].state) {
            Some(st) => Ok(st),
            None => Err(MonitorError::InvalidState),
        }
    }

    pub fn tier_stats(&self, tier: TierId) -> (stats: TierStats) {
        let mut total: u32 = 0;
        let mut empty: u32 = 0;
        let mut mutable: u32 = 0;
        let mut sealing: u32 = 0;
        let mut published: u32 = 0;
        let mut draining: u32 = 0;
        let len = self.metas.len();
        let mut i: usize = 0;
        while i < len
            invariant
                i <= len,
                len == self.metas@.len(),
                total <= i,
                empty <= total,
                mutable <= total,
                sealing <= total,
                published <= total,
                draining <= total,
            decreases len - i,
        {
            let m = self.metas[i];
            if m.tier.0 == tier.0 && total < u32::MAX {
                total = total + 1;
                if m.state == STATE_EMPTY {
                    empty = empty + 1;
                } else if m.state == STATE_MUTABLE {
                    mutable = mutable + 1;
                } else if m.state == STATE_SEALING {
                    sealing = sealing + 1;
                } else if m.state == STATE_PUBLISHED {
                    published = published + 1;
                } else if m.state == STATE_DRAINING {
                    draining = draining + 1;
                }
            }
            i += 1;
        }
        TierStats {
            total_slots: total,
            empty_slots: empty,
            mutable_slots: mutable,
            sealing_slots: sealing,
            published_slots: published,
            draining_slots: draining,
        }
    }

    proof fn lemma_same_read_tickets_cover(
        a: SlotMeta,
        b: SlotMeta,
        ovf: Seq<u64>,
        timelines: &TimelineTable,
    )
        requires
            a.flags == b.flags,
            a.inline_read_tickets == b.inline_read_tickets,
        ensures
            forall|r: TransferEvent| #[trigger]
                a.read_tickets_cover(ovf, timelines, r) == b.read_tickets_cover(ovf, timelines, r),
    {
    }

    proof fn lemma_single_slot_update_well_formed(
        &self,
        before: &Self,
        idx: int,
        id: InstanceId,
        ver_id: InstanceId,
        node: NodeId,
        timelines: &TimelineTable,
        ledger: &KnowledgeLedger,
    )
        requires
            before.well_formed(id, ver_id, node, timelines, ledger),
            0 <= idx < before.metas@.len(),
            self.metas@.len() == before.metas@.len(),
            self.overflow@.len() == before.overflow@.len(),
            self.frame_indices@ == before.frame_indices@,
            self.ghosts@.dom() == before.ghosts@.dom(),
            forall|j: int|
                #![trigger self.metas@[j]]
                #![trigger self.overflow@[j]]
                #![trigger self.ghosts@[j as nat]]
                0 <= j < self.metas@.len() && j != idx ==> self.metas@[j] == before.metas@[j]
                    && self.overflow@[j] == before.overflow@[j] && self.ghosts@[j as nat]
                    == before.ghosts@[j as nat],
            self.ghosts@[idx as nat].slot_ref.loc == before.ghosts@[idx as nat].slot_ref.loc,
            slot_well_formed(
                self.metas@[idx],
                self.overflow@[idx]@,
                self.ghosts@[idx as nat],
                id,
                ver_id,
                node,
                timelines,
                ledger,
            ),
        ensures
            self.well_formed(id, ver_id, node, timelines, ledger),
    {
        assert forall|j: int|
            #![trigger self.metas@[j]]
            #![trigger self.overflow@[j]]
            #![trigger self.ghosts@[j as nat]]
            0 <= j < self.metas@.len() implies slot_well_formed(
            self.metas@[j],
            self.overflow@[j]@,
            self.ghosts@[j as nat],
            id,
            ver_id,
            node,
            timelines,
            ledger,
        ) by {
            if j != idx {
                assert(before.metas@[j] == self.metas@[j]);
                assert(before.overflow@[j] == self.overflow@[j]);
                assert(before.ghosts@[j as nat] == self.ghosts@[j as nat]);
            }
        }
        assert forall|i: nat, j: nat|
            i < self.metas@.len() && j < self.metas@.len() && i
                != j implies #[trigger] self.ghosts@[i].slot_ref.loc
            != #[trigger] self.ghosts@[j].slot_ref.loc by {
            if i != idx as nat {
                assert(self.metas@[i as int] == before.metas@[i as int]);
                assert(self.ghosts@[i] == before.ghosts@[i]);
            }
            if j != idx as nat {
                assert(self.metas@[j as int] == before.metas@[j as int]);
                assert(self.ghosts@[j] == before.ghosts@[j]);
            }
            assert(self.ghosts@[i].slot_ref.loc == before.ghosts@[i].slot_ref.loc);
            assert(self.ghosts@[j].slot_ref.loc == before.ghosts@[j].slot_ref.loc);
        }
    }

    /// Borrow the persistent `VersionBinding` of a `Published` slot.
    pub proof fn borrow_version_binding(
        tracked &self,
        slot: SlotId,
        id: InstanceId,
        ver_id: InstanceId,
        node: NodeId,
        timelines: &TimelineTable,
        ledger: &KnowledgeLedger,
    ) -> (tracked vb: &VersionBinding)
        requires
            self.well_formed(id, ver_id, node, timelines, ledger),
            self.valid_slot_id(slot),
            self.meta_spec(slot).state == STATE_PUBLISHED,
        ensures
            vb.instance_id() == ver_id,
            vb.key() == self.meta_spec(slot).version,
    {
        let tracked g = self.ghosts.borrow().tracked_borrow(slot.0 as nat);
        assert(self.metas@[slot.0 as int].state == STATE_PUBLISHED);
        g.version_binding.tracked_borrow()
    }

    /// Extract the `ValueCertificate` of a `Published` slot as ghost.
    pub proof fn lemma_published_has_cert(
        &self,
        slot: SlotId,
        id: InstanceId,
        ver_id: InstanceId,
        node: NodeId,
        timelines: &TimelineTable,
        ledger: &KnowledgeLedger,
    )
        requires
            self.well_formed(id, ver_id, node, timelines, ledger),
            self.valid_slot_id(slot),
            self.meta_spec(slot).state == STATE_PUBLISHED,
        ensures
            self.ghost_spec(slot).cert is Some,
            self.ghost_spec(slot).version_binding is Some,
    {
        assert(self.metas@[slot.0 as int].state == STATE_PUBLISHED);
    }

    closed spec fn appended_one_slot(&self, before: &Self, idx: nat) -> bool {
        &&& before.metas@.len() == idx
        &&& self.metas@.len() == idx + 1
        &&& self.overflow@.len() == idx + 1
        &&& self.frame_indices@.len() == idx + 1
        &&& self.ghosts@.dom() == before.ghosts@.dom().insert(idx)
        &&& forall|j: int|
            0 <= j < idx ==> self.metas@[j] == before.metas@[j] && self.overflow@[j]
                == before.overflow@[j] && self.frame_indices@[j] == before.frame_indices@[j]
        &&& forall|j: nat| j < idx ==> self.ghosts@[j] == before.ghosts@[j]
    }

    pub open spec fn slots_empty_in_range(
        &self,
        lo: nat,
        hi: nat,
        arena: ArenaId,
        tier: TierId,
        slot_bytes: u64,
    ) -> bool {
        forall|s: SlotId|
            #![trigger self.meta_spec(s)]
            #![trigger self.ghost_spec(s)]
            lo <= (s.0 as nat) < hi ==> {
                let m = self.meta_spec(s);
                let g = self.ghost_spec(s);
                &&& m.state == STATE_EMPTY && m.tier == tier && m.arena == arena
                &&& g.slot_ref.slot_len == slot_bytes
                &&& g.active_pin_shares == Set::<TransferShare>::empty()
                &&& g.active_fenced_shares == Set::<TransferShare>::empty()
            }
    }

    proof fn lemma_append_slot_step(
        &self,
        before: &Self,
        k: u32,
        num_slots: u32,
        start: usize,
        id: InstanceId,
        ver_id: InstanceId,
        node: NodeId,
        space: MemorySpace,
        timelines: &TimelineTable,
        ledger: &KnowledgeLedger,
    )
        requires
            before.well_formed(id, ver_id, node, timelines, ledger),
            start + num_slots <= MAX_SLOTS,
            k < num_slots,
            self.appended_one_slot(before, (start + k as usize) as nat),
            !before.has_loc(SlotLoc { node, space, slot_index: k as nat }),
            slot_well_formed(
                self.metas@[(start + k) as int],
                self.overflow@[(start + k) as int]@,
                self.ghosts@[(start + k) as nat],
                id,
                ver_id,
                node,
                timelines,
                ledger,
            ),
            self.ghosts@[(start + k) as nat].slot_ref.loc == (SlotLoc {
                node,
                space,
                slot_index: k as nat,
            }),
        ensures
            self.well_formed(id, ver_id, node, timelines, ledger),
            forall|j: nat|
                #![trigger before.has_loc(SlotLoc { node, space, slot_index: j })]
                #![trigger self.has_loc(SlotLoc { node, space, slot_index: j })]
                k + 1 <= j < num_slots && !before.has_loc(SlotLoc { node, space, slot_index: j })
                    ==> !self.has_loc(SlotLoc { node, space, slot_index: j }),
    {
        let idx = (start + k as usize) as nat;
        let loc = SlotLoc { node, space, slot_index: k as nat };
        assert forall|j: int|
            #![trigger self.metas@[j]]
            #![trigger self.overflow@[j]]
            #![trigger self.ghosts@[j as nat]]
            0 <= j < self.metas@.len() implies slot_well_formed(
            self.metas@[j],
            self.overflow@[j]@,
            self.ghosts@[j as nat],
            id,
            ver_id,
            node,
            timelines,
            ledger,
        ) by {
            if j < idx as int {
                assert(before.metas@[j] == self.metas@[j] && before.overflow@[j]
                    == self.overflow@[j]);
                assert(before.ghosts@[j as nat] == self.ghosts@[j as nat]);
            }
        }
        assert forall|a: nat, b: nat|
            a < self.metas@.len() && b < self.metas@.len() && a
                != b implies #[trigger] self.ghosts@[a].slot_ref.loc
            != #[trigger] self.ghosts@[b].slot_ref.loc by {
            if a < idx && b < idx {
                assert(before.ghosts@[a].slot_ref.loc != before.ghosts@[b].slot_ref.loc);
            } else if a == idx {
                assert(before.slot_loc_spec(SlotId(b as u32)) == before.ghosts@[b].slot_ref.loc);
            } else {
                assert(before.slot_loc_spec(SlotId(a as u32)) == before.ghosts@[a].slot_ref.loc);
            }
        }
        assert forall|j: nat|
            #![trigger before.has_loc(SlotLoc { node, space, slot_index: j })]
            #![trigger self.has_loc(SlotLoc { node, space, slot_index: j })]
            k + 1 <= j < num_slots && !before.has_loc(
                SlotLoc { node, space, slot_index: j },
            ) implies !self.has_loc(SlotLoc { node, space, slot_index: j }) by {
            let jl = SlotLoc { node, space, slot_index: j };
            if self.has_loc(jl) {
                let w = choose|w: u32|
                    (w as nat) < self.len_spec() && #[trigger] self.slot_loc_spec(SlotId(w)) == jl;
                if (w as nat) < idx {
                    assert(before.slot_loc_spec(SlotId(w)) == jl);
                } else {
                    assert(w as nat == idx && jl == loc);
                }
            }
        }
    }

    pub proof fn lemma_slot_well_formed_at(
        &self,
        slot: SlotId,
        id: InstanceId,
        ver_id: InstanceId,
        node: NodeId,
        timelines: &TimelineTable,
        ledger: &KnowledgeLedger,
    )
        requires
            self.well_formed(id, ver_id, node, timelines, ledger),
            self.valid_slot_id(slot),
        ensures
            slot_well_formed(
                self.meta_spec(slot),
                self.overflow_spec(slot),
                self.ghost_spec(slot),
                id,
                ver_id,
                node,
                timelines,
                ledger,
            ),
    {
    }

    pub proof fn lemma_distinct_slots_disjoint_locs(
        &self,
        a: SlotId,
        b: SlotId,
        id: InstanceId,
        ver_id: InstanceId,
        node: NodeId,
        timelines: &TimelineTable,
        ledger: &KnowledgeLedger,
    )
        requires
            self.well_formed(id, ver_id, node, timelines, ledger),
            self.valid_slot_id(a),
            self.valid_slot_id(b),
            a != b,
        ensures
            self.slot_loc_spec(a) != self.slot_loc_spec(b),
    {
    }

    /// Preserve `SlotTable::well_formed` across monotone timeline and non-conflicting ledger growth.
    pub proof fn lemma_preserve_monotone(
        &self,
        id: InstanceId,
        ver_id: InstanceId,
        node: NodeId,
        t_before: &TimelineTable,
        t_after: &TimelineTable,
        l_before: &KnowledgeLedger,
        l_after: &KnowledgeLedger,
    )
        requires
            l_before.valid(id, node),
            self.well_formed(id, ver_id, node, t_before, l_before),
            timelines_monotone(t_before, t_after),
            l_after.extends(*l_before),
            forall|s: SlotId, e: TransferEvent|
                self.valid_slot_id(s) && #[trigger] l_after.submitted.dom().contains(e)
                    && !l_before.submitted.dom().contains(e)
                    ==> !l_after.submitted.map()[e].access.writes.contains(
                    #[trigger] self.slot_loc_spec(s),
                ),
        ensures
            self.well_formed(id, ver_id, node, t_after, l_after),
    {
        broadcast use vstd::imap::group_imap_lemmas, vstd::iset::group_iset_lemmas;

        KnowledgeLedger::lemma_extends_citations(*l_before, *l_after, node);
        assert forall|i: int| 0 <= i < self.metas@.len() implies #[trigger] slot_well_formed(
            self.metas@[i],
            self.overflow@[i]@,
            self.ghosts@[i as nat],
            id,
            ver_id,
            node,
            t_after,
            l_after,
        ) by {
            let meta = self.metas@[i];
            let ovf = self.overflow@[i]@;
            let g = self.ghosts@[i as nat];
            let s = SlotId(i as u32);
            assert(self.valid_slot_id(s) && self.slot_loc_spec(s) == g.slot_ref.loc);
            assert(slot_well_formed(meta, ovf, g, id, ver_id, node, t_before, l_before));
            assert(preserves_slot(*l_before, *l_after, g.slot_ref.loc));
            Self::lemma_preserve_one_slot_monotone(
                meta,
                ovf,
                g,
                id,
                ver_id,
                node,
                t_before,
                t_after,
                l_before,
                l_after,
            );
        }
    }

    proof fn lemma_preserve_one_slot_monotone(
        meta: SlotMeta,
        ovf: Seq<u64>,
        g: SlotGhost,
        id: InstanceId,
        ver_id: InstanceId,
        node: NodeId,
        t_before: &TimelineTable,
        t_after: &TimelineTable,
        l_before: &KnowledgeLedger,
        l_after: &KnowledgeLedger,
    )
        requires
            l_before.valid(id, node),
            slot_well_formed(meta, ovf, g, id, ver_id, node, t_before, l_before),
            timelines_monotone(t_before, t_after),
            preserves_slot(*l_before, *l_after, g.slot_ref.loc),
        ensures
            slot_well_formed(meta, ovf, g, id, ver_id, node, t_after, l_after),
    {
        broadcast use vstd::iset::group_iset_lemmas;

        KnowledgeLedger::lemma_extends_citations(*l_before, *l_after, node);
        lemma_monotone_preserves_ticket(t_before, t_after, meta.last_write_ticket);
        assert forall|j: int| 0 <= j < 4 implies t_after.valid_ticket(
            #[trigger] meta.inline_read_tickets[j],
        ) by {
            lemma_monotone_preserves_ticket(t_before, t_after, meta.inline_read_tickets[j]);
        }
        assert forall|t: int| 0 <= t < ovf.len() implies #[trigger] ovf[t] < t_after.next_seq_spec(
            t as u16,
        ) by {
            assert(ovf[t] < t_before.next_seq_spec(t as u16));
        }
        let base = slot_base_frontier(g.token.value());
        if let Some(w) = base.last_writer {
            if !l_before.citations(node).contains(w) {
                lemma_monotone_preserves_ticket_covers(
                    t_before,
                    t_after,
                    meta.last_write_ticket,
                    w,
                );
            }
        }
        assert forall|r: TransferEvent| #[trigger]
            base.readers.contains(r) implies l_after.citations(node).contains(r)
            || meta.read_tickets_cover(ovf, t_after, r) by {
            if !l_before.citations(node).contains(r) {
                if meta.overflow() {
                    let t = choose|t: int|
                        0 <= t < ovf.len() && #[trigger] ovf[t] > 0 && t_before.ticket_covers(
                            Ticket { timeline: t as u16, seq: ovf[t] },
                            r,
                        );
                    let tk = Ticket { timeline: t as u16, seq: ovf[t] };
                    assert(t_before.valid_ticket(tk));
                    lemma_monotone_preserves_ticket_covers(t_before, t_after, tk, r);
                } else {
                    let j = choose|j: int|
                        0 <= j < 4 && #[trigger] meta.inline_read_tickets[j] != Ticket::NONE
                            && t_before.ticket_covers(meta.inline_read_tickets[j], r);
                    lemma_monotone_preserves_ticket_covers(
                        t_before,
                        t_after,
                        meta.inline_read_tickets[j],
                        r,
                    );
                }
            }
        }
        if meta.state == STATE_PUBLISHED {
            replica_survives_disjoint_writes(*l_before, *l_after, node, g.cert.unwrap());
        }
        if meta.state == STATE_SEALING {
            let pw = g.pending_write.unwrap();
            pw.preserve(*l_before, *l_after, node);
            if meta.last_write_ticket != Ticket::NONE {
                assert(t_before.issued(
                    meta.last_write_ticket.timeline,
                    meta.last_write_ticket.seq,
                ));
            }
        }
    }

    fn push_empty_slot(
        &mut self,
        arena: ArenaId,
        tier: TierId,
        slot_bytes: u64,
        k: u32,
        num_slots: u32,
        start: usize,
        Ghost(id): Ghost<InstanceId>,
        Ghost(ver_id): Ghost<InstanceId>,
        Ghost(node): Ghost<NodeId>,
        Ghost(space): Ghost<MemorySpace>,
        Tracked(tok): Tracked<SlotToken>,
        Ghost(timelines): Ghost<&TimelineTable>,
        Tracked(ledger): Tracked<&KnowledgeLedger>,
    )
        requires
            old(self).well_formed(id, ver_id, node, timelines, ledger),
            old(self).len_spec() == start + k,
            start + num_slots <= MAX_SLOTS,
            k < num_slots,
            slot_bytes > 0,
            tok.well_formed(),
            tok.instance_id() == id,
            tok.loc() == (SlotLoc { node, space, slot_index: k as nat }),
            tok.value() == Slot::Owned(vericache_tokens::tracked::untouched()),
            !old(self).has_loc(SlotLoc { node, space, slot_index: k as nat }),
        ensures
            final(self).well_formed(id, ver_id, node, timelines, ledger),
            final(self).len_spec() == old(self).len_spec() + 1,
            forall|s: SlotId|
                #![trigger final(self).meta_spec(s)]
                #![trigger final(self).ghost_spec(s)]
                old(self).valid_slot_id(s) ==> final(self).meta_spec(s) == old(self).meta_spec(s)
                    && final(self).ghost_spec(s) == old(self).ghost_spec(s),
            ({
                let ns = SlotId((start + k as usize) as u32);
                let m = final(self).meta_spec(ns);
                let g = final(self).ghost_spec(ns);
                &&& m.state == STATE_EMPTY
                &&& m.tier == tier
                &&& m.arena == arena
                &&& g.slot_ref.slot_len == slot_bytes
                &&& g.active_pin_shares == Set::<TransferShare>::empty()
                &&& g.active_fenced_shares == Set::<TransferShare>::empty()
            }),
            forall|j: nat|
                #![trigger old(self).has_loc(SlotLoc { node, space, slot_index: j })]
                #![trigger final(self).has_loc(SlotLoc { node, space, slot_index: j })]
                k + 1 <= j < num_slots && !old(self).has_loc(SlotLoc { node, space, slot_index: j })
                    ==> !final(self).has_loc(SlotLoc { node, space, slot_index: j }),
    {
        let ghost before_step = *self;
        let ghost idx = (start + k as usize) as nat;
        let ghost loc = SlotLoc { node, space, slot_index: k as nat };
        let ghost sref = SlotRef::full(loc, slot_bytes);
        self.metas.push(SlotMeta::empty_meta(arena, tier));
        self.overflow.push(Vec::new());
        self.frame_indices.push(k);
        proof {
            broadcast use vstd::map::group_map_lemmas;

            let tracked g = SlotGhost {
                slot_ref: sref,
                token: tok,
                cert: None,
                version_binding: None,
                pending_write: None,
                active_pin_shares: Set::empty(),
                active_fenced_shares: Set::empty(),
            };
            self.ghosts.borrow_mut().tracked_insert(idx, g);
            assert(slot_well_formed(
                self.metas@[idx as int],
                self.overflow@[idx as int]@,
                self.ghosts@[idx],
                id,
                ver_id,
                node,
                timelines,
                ledger,
            )) by {
                broadcast use vstd::iset::group_iset_lemmas, vstd::set::group_set_lemmas;

            }
            self.lemma_append_slot_step(
                &before_step,
                k,
                num_slots,
                start,
                id,
                ver_id,
                node,
                space,
                timelines,
                ledger,
            );
        }
    }

    pub open spec fn fresh_tier_tokens(
        &self,
        tokens: Map<nat, SlotToken>,
        lo: u32,
        num_slots: u32,
        id: InstanceId,
        node: NodeId,
        space: MemorySpace,
    ) -> bool {
        &&& forall|j: nat| lo <= j < num_slots <==> #[trigger] tokens.contains_key(j)
        &&& forall|j: nat|
            lo <= j < num_slots ==> {
                let loc = SlotLoc { node, space, slot_index: j };
                let tok = #[trigger] tokens[j];
                &&& tok.well_formed() && tok.instance_id() == id && tok.loc() == loc
                &&& tok.value() == Slot::Owned(vericache_tokens::tracked::untouched())
                &&& !self.has_loc(loc)
            }
    }

    pub open spec fn prefix_unchanged(&self, before: &Self, bound: nat) -> bool {
        forall|s: SlotId|
            #![trigger self.meta_spec(s)]
            #![trigger self.ghost_spec(s)]
            #![trigger before.meta_spec(s)]
            #![trigger before.ghost_spec(s)]
            (s.0 as nat) < bound ==> self.meta_spec(s) == before.meta_spec(s) && self.ghost_spec(s)
                == before.ghost_spec(s)
    }

    proof fn lemma_extend_empty_range(
        &self,
        before: &Self,
        start: nat,
        k: u32,
        arena: ArenaId,
        tier: TierId,
        slot_bytes: u64,
    )
        requires
            before.len_spec() == start + k,
            self.len_spec() == start + k + 1,
            before.slots_empty_in_range(start, (start + k) as nat, arena, tier, slot_bytes),
            self.prefix_unchanged(before, (start + k) as nat),
            ({
                let ns = SlotId((start + k) as u32);
                let m = self.meta_spec(ns);
                let g = self.ghost_spec(ns);
                &&& m.state == STATE_EMPTY && m.tier == tier && m.arena == arena
                &&& g.slot_ref.slot_len == slot_bytes
                &&& g.active_pin_shares == Set::<TransferShare>::empty()
                &&& g.active_fenced_shares == Set::<TransferShare>::empty()
            }),
        ensures
            self.slots_empty_in_range(start, (start + k + 1) as nat, arena, tier, slot_bytes),
    {
        assert forall|s: SlotId|
            #![trigger self.meta_spec(s)]
            #![trigger self.ghost_spec(s)]
            start <= (s.0 as nat) < start + k implies self.meta_spec(s) == before.meta_spec(s)
            && self.ghost_spec(s) == before.ghost_spec(s) by {}
    }

    /// Append `num_slots` fresh empty slots for a newly registered tier.
    pub fn append_tier_slots(
        &mut self,
        arena: ArenaId,
        tier: TierId,
        slot_bytes: u64,
        num_slots: u32,
        Ghost(id): Ghost<InstanceId>,
        Ghost(ver_id): Ghost<InstanceId>,
        Ghost(node): Ghost<NodeId>,
        Ghost(space): Ghost<MemorySpace>,
        Tracked(tokens_in): Tracked<Map<nat, SlotToken>>,
        Ghost(timelines): Ghost<&TimelineTable>,
        Tracked(ledger): Tracked<&KnowledgeLedger>,
    ) -> (r: Result<SlotId, MonitorError>)
        requires
            old(self).well_formed(id, ver_id, node, timelines, ledger),
            slot_bytes > 0,
            old(self).fresh_tier_tokens(tokens_in, 0, num_slots, id, node, space),
        ensures
            final(self).well_formed(id, ver_id, node, timelines, ledger),
            match r {
                Err(_) => *final(self) == *old(self),
                Ok(first) => {
                    &&& first.0 as nat == old(self).len_spec()
                    &&& final(self).len_spec() == old(self).len_spec() + num_slots
                    &&& final(self).prefix_unchanged(old(self), old(self).len_spec())
                    &&& final(self).slots_empty_in_range(
                        old(self).len_spec(),
                        final(self).len_spec(),
                        arena,
                        tier,
                        slot_bytes,
                    )
                },
            },
    {
        let tracked mut tokens = tokens_in;
        let start = self.metas.len();
        if (num_slots as usize) > MAX_SLOTS || start > MAX_SLOTS - (num_slots as usize) {
            return Err(MonitorError::CapacityExhausted);
        }
        let mut k: u32 = 0;
        while k < num_slots
            invariant
                k <= num_slots,
                start == old(self).len_spec(),
                start + num_slots <= MAX_SLOTS,
                slot_bytes > 0,
                self.len_spec() == start + k,
                self.well_formed(id, ver_id, node, timelines, ledger),
                self.fresh_tier_tokens(tokens, k, num_slots, id, node, space),
                self.prefix_unchanged(old(self), start as nat),
                self.slots_empty_in_range(
                    start as nat,
                    (start + k) as nat,
                    arena,
                    tier,
                    slot_bytes,
                ),
            decreases num_slots - k,
        {
            let ghost before_step = *self;
            let tracked tok = tokens.tracked_remove(k as nat);
            self.push_empty_slot(
                arena,
                tier,
                slot_bytes,
                k,
                num_slots,
                start,
                Ghost(id),
                Ghost(ver_id),
                Ghost(node),
                Ghost(space),
                Tracked(tok),
                Ghost(timelines),
                Tracked(ledger),
            );
            proof {
                assert forall|j: nat| k + 1 <= j < num_slots implies !#[trigger] self.has_loc(
                    SlotLoc { node, space, slot_index: j },
                ) by {
                    let _ = tokens[j];
                }
                self.lemma_extend_empty_range(
                    &before_step,
                    start as nat,
                    k,
                    arena,
                    tier,
                    slot_bytes,
                );
            }
            k += 1;
        }
        Ok(SlotId(start as u32))
    }

    /// Allocate a mutable slot in `tier` (Observed Reclamation path), returning a move-only `MutTicket`.
    pub fn alloc_mut(
        &mut self,
        tenant: TenantId,
        tier: TierId,
        timelines: &TimelineTable,
        Ghost(id): Ghost<InstanceId>,
        Ghost(ver_id): Ghost<InstanceId>,
        Ghost(node): Ghost<NodeId>,
        Tracked(ledger): Tracked<&KnowledgeLedger>,
    ) -> (r: Result<MutTicket, MonitorError>)
        requires
            timelines.well_formed(id, node, ledger),
            old(self).well_formed(id, ver_id, node, timelines, ledger),
        ensures
            final(self).well_formed(id, ver_id, node, timelines, ledger),
            final(self).len_spec() == old(self).len_spec(),
            match r {
                Err(_) => *final(self) == *old(self),
                Ok(tk) => {
                    let sid = tk.slot_spec();
                    &&& final(self).unchanged_except(old(self), sid)
                    &&& final(self).shares_unchanged_at(old(self), sid)
                    &&& old(self).meta_spec(sid).state == STATE_EMPTY
                    &&& final(self).meta_spec(sid).state == STATE_MUTABLE
                    &&& final(self).meta_spec(sid).tier == tier
                    &&& final(self).meta_spec(sid).tenant == tenant
                    &&& tk.valid_for(
                        id,
                        sid,
                        final(self).meta_spec(sid).generation,
                        final(self).slot_loc_spec(sid),
                    )
                },
            },
    {
        proof {
            timelines.lemma_well_formed_bounds(id, node, ledger);
        }
        let len = self.metas.len();
        let mut i: usize = 0;
        while i < len
            invariant
                i <= len,
                len == self.metas@.len(),
                timelines.bounds_ok(),
                self.well_formed(id, ver_id, node, timelines, ledger),
                *self == *old(self),
            decreases len - i,
        {
            let mut m = self.metas[i];
            if m.tier.0 == tier.0 && m.state == STATE_EMPTY && m.generation < u64::MAX
                && m.is_reclaimable(self.overflow[i].as_slice(), timelines) {
                let next_gen = m.generation + 1;
                m.state = STATE_MUTABLE;
                m.tenant = tenant;
                m.generation = next_gen;
                m.version = VersionId::NONE;
                self.metas.set(i, m);
                proof {
                    Self::lemma_same_read_tickets_cover(
                        old(self).metas@[i as int],
                        m,
                        self.overflow@[i as int]@,
                        timelines,
                    );
                    self.lemma_single_slot_update_well_formed(
                        old(self),
                        i as int,
                        id,
                        ver_id,
                        node,
                        timelines,
                        ledger,
                    );
                }
                let sid = SlotId(i as u32);
                let fidx = self.frame_indices[i];
                let tracked right = MutRight::mint(
                    id,
                    sid,
                    next_gen,
                    self.ghosts@[i as nat].slot_ref.loc,
                );
                return Ok(
                    MutTicket::new_internal(sid, next_gen, m.arena, m.tier, fidx, Tracked(right)),
                );
            }
            i += 1;
        }
        Err(MonitorError::CapacityExhausted)
    }

    /// Allocate a mutable slot via same-FIFO-stream Ordered Handoff (without waiting for host observation).
    pub fn alloc_mut_ordered_handoff(
        &mut self,
        tenant: TenantId,
        tier: TierId,
        target_tl: u16,
        timelines: &TimelineTable,
        Ghost(id): Ghost<InstanceId>,
        Ghost(ver_id): Ghost<InstanceId>,
        Ghost(node): Ghost<NodeId>,
        Tracked(ledger): Tracked<&KnowledgeLedger>,
    ) -> (r: Result<MutTicket, MonitorError>)
        requires
            timelines.well_formed(id, node, ledger),
            old(self).well_formed(id, ver_id, node, timelines, ledger),
        ensures
            final(self).well_formed(id, ver_id, node, timelines, ledger),
            final(self).len_spec() == old(self).len_spec(),
            match r {
                Err(_) => *final(self) == *old(self),
                Ok(tk) => {
                    let sid = tk.slot_spec();
                    &&& final(self).unchanged_except(old(self), sid)
                    &&& final(self).shares_unchanged_at(old(self), sid)
                    &&& old(self).meta_spec(sid).ordered_handoff_eligible(timelines, target_tl)
                    &&& final(self).meta_spec(sid).state == STATE_MUTABLE
                    &&& final(self).meta_spec(sid).tier == tier
                    &&& final(self).meta_spec(sid).tenant == tenant
                    &&& tk.valid_for(
                        id,
                        sid,
                        final(self).meta_spec(sid).generation,
                        final(self).slot_loc_spec(sid),
                    )
                },
            },
    {
        proof {
            timelines.lemma_well_formed_bounds(id, node, ledger);
        }
        let len = self.metas.len();
        let mut i: usize = 0;
        while i < len
            invariant
                i <= len,
                len == self.metas@.len(),
                timelines.bounds_ok(),
                self.well_formed(id, ver_id, node, timelines, ledger),
                *self == *old(self),
            decreases len - i,
        {
            let mut m = self.metas[i];
            if m.tier.0 == tier.0 && m.generation < u64::MAX && m.is_ordered_handoff_eligible(
                timelines,
                target_tl,
            ) {
                let next_gen = m.generation + 1;
                m.state = STATE_MUTABLE;
                m.tenant = tenant;
                m.generation = next_gen;
                m.version = VersionId::NONE;
                self.metas.set(i, m);
                proof {
                    Self::lemma_same_read_tickets_cover(
                        old(self).metas@[i as int],
                        m,
                        self.overflow@[i as int]@,
                        timelines,
                    );
                    self.lemma_single_slot_update_well_formed(
                        old(self),
                        i as int,
                        id,
                        ver_id,
                        node,
                        timelines,
                        ledger,
                    );
                }
                let sid = SlotId(i as u32);
                let fidx = self.frame_indices[i];
                let tracked right = MutRight::mint(
                    id,
                    sid,
                    next_gen,
                    self.ghosts@[i as nat].slot_ref.loc,
                );
                return Ok(
                    MutTicket::new_internal(sid, next_gen, m.arena, m.tier, fidx, Tracked(right)),
                );
            }
            i += 1;
        }
        Err(MonitorError::CapacityExhausted)
    }

    pub open spec fn seal_write_pre(
        &self,
        sid: SlotId,
        write_ticket: Ticket,
        pending_write: PendingWriteProof,
        timelines: &TimelineTable,
        node: NodeId,
        ledger: &KnowledgeLedger,
    ) -> bool {
        self.valid_slot_id(sid) ==> {
            let sref = self.slot_ref_spec(sid);
            &&& pending_write.certificate.slot == sref
            &&& pending_write.pending(*ledger, node)
            &&& (write_ticket == Ticket::NONE ==> ledger.citations(node).contains(
                pending_write.writer,
            ))
            &&& (write_ticket != Ticket::NONE ==> timelines.event_at_spec(
                write_ticket.timeline,
                write_ticket.seq,
            ) == pending_write.writer)
            &&& match slot_base_frontier(self.ghost_spec(sid).token.value()).last_writer {
                None => true,
                Some(w) => ledger.citations(node).contains(w) || (write_ticket != Ticket::NONE
                    && timelines.ticket_covers(write_ticket, w)),
            }
        }
    }

    fn validate_seal_mut(
        &self,
        ticket: &MutTicket,
        key: ScopedKey,
        write_ticket: Ticket,
        timelines: &TimelineTable,
    ) -> (r: Result<(usize, SlotMeta), MonitorError>)
        requires
            timelines.bounds_ok(),
        ensures
            match r {
                Err(_) => true,
                Ok((idx, m)) => {
                    &&& idx == ticket.slot_spec().0 as usize
                    &&& idx < self.metas@.len()
                    &&& m == self.metas@[idx as int]
                    &&& m.state == STATE_MUTABLE
                    &&& m.generation == ticket.generation_spec()
                    &&& key.tenant == m.tenant
                    &&& key.arena == m.arena
                    &&& timelines.valid_ticket(write_ticket)
                },
            },
    {
        let idx = ticket.slot().0 as usize;
        if idx >= self.metas.len() {
            return Err(MonitorError::InvalidSlot);
        }
        let m = self.metas[idx];
        if m.state != STATE_MUTABLE || m.generation != ticket.generation() {
            return Err(MonitorError::InvalidState);
        }
        if key.tenant.0 != m.tenant.0 {
            return Err(MonitorError::TenantMismatch);
        }
        if key.arena.0 != m.arena.0 {
            return Err(MonitorError::InvalidArena);
        }
        if !timelines.contains_ticket(write_ticket) {
            return Err(MonitorError::InvalidTicket);
        }
        Ok((idx, m))
    }

    pub open spec fn sealed_slot_post(
        &self,
        before: &Self,
        sid: SlotId,
        key: ScopedKey,
        pin: PinTicket,
        id: InstanceId,
        sh: TransferShare,
    ) -> bool {
        &&& self.unchanged_except(before, sid)
        &&& before.meta_spec(sid).state == STATE_MUTABLE
        &&& pin.valid_for(id, sid, self.meta_spec(sid).generation, self.slot_loc_spec(sid))
        &&& pin.lease_spec().share() == sh
        &&& self.meta_spec(sid).state == STATE_SEALING
        &&& self.meta_spec(sid).key == key
        &&& self.meta_spec(sid).active_local_pins == 1
        &&& self.ghost_spec(sid).active_pin_shares == before.ghost_spec(
            sid,
        ).active_pin_shares.insert(sh)
        &&& self.ghost_spec(sid).active_fenced_shares == before.ghost_spec(sid).active_fenced_shares
    }

    /// Consume a move-only `MutTicket`, transition `Mutable -> Sealing`, and return a `PinTicket`.
    pub fn seal_mut(
        &mut self,
        ticket: MutTicket,
        key: ScopedKey,
        write_ticket: Ticket,
        Ghost(pending_write): Ghost<PendingWriteProof>,
        timelines: &TimelineTable,
        Tracked(inst): Tracked<&HistoryTokens::Instance<TransferDomain>>,
        Tracked(fresh_share): Tracked<UnusedShare>,
        Ghost(ver_id): Ghost<InstanceId>,
        Ghost(node): Ghost<NodeId>,
        Tracked(ledger): Tracked<&KnowledgeLedger>,
    ) -> (r: Result<PinTicket, MonitorError>)
        requires
            timelines.well_formed(inst.id(), node, ledger),
            old(self).well_formed(inst.id(), ver_id, node, timelines, ledger),
            fresh_share.instance_id() == inst.id(),
            old(self).seal_write_pre(
                ticket.slot_spec(),
                write_ticket,
                pending_write,
                timelines,
                node,
                ledger,
            ),
        ensures
            final(self).well_formed(inst.id(), ver_id, node, timelines, ledger),
            final(self).len_spec() == old(self).len_spec(),
            match r {
                Err(_) => *final(self) == *old(self),
                Ok(pin) => final(self).sealed_slot_post(
                    old(self),
                    ticket.slot_spec(),
                    key,
                    pin,
                    inst.id(),
                    fresh_share.element(),
                ),
            },
    {
        proof {
            timelines.lemma_well_formed_bounds(inst.id(), node, ledger);
        }
        let sid = ticket.slot();
        let (idx, mut m) = match self.validate_seal_mut(&ticket, key, write_ticket, timelines) {
            Ok(pair) => pair,
            Err(e) => return Err(e),
        };
        m.state = STATE_SEALING;
        m.key = key;
        m.last_write_ticket = write_ticket;
        m.active_local_pins = 1;
        self.metas.set(idx, m);
        let fidx = self.frame_indices[idx];
        let tracked lease: ShareLease;
        proof {
            broadcast use vstd::map::group_map_lemmas, vstd::set::group_set_lemmas;

            let tracked mut g = self.ghosts.borrow_mut().tracked_remove(idx as nat);
            assert(g.active_pin_shares.len() == 0 && g.active_fenced_shares.len() == 0);
            let tracked (Tracked(new_tok), Tracked(sh_lease)) = lend_one_share(
                inst,
                g.token,
                fresh_share,
                Set::empty(),
            );
            g.token = new_tok;
            g.pending_write = Some(pending_write);
            g.active_pin_shares = g.active_pin_shares.insert(sh_lease.share());
            assert(g.active_pin_shares.union(g.active_fenced_shares) =~= Set::empty().insert(
                sh_lease.share(),
            ));
            self.ghosts.borrow_mut().tracked_insert(idx as nat, g);
            lease = sh_lease;
            Self::lemma_same_read_tickets_cover(
                old(self).metas@[idx as int],
                m,
                self.overflow@[idx as int]@,
                timelines,
            );
            self.lemma_single_slot_update_well_formed(
                old(self),
                idx as int,
                inst.id(),
                ver_id,
                node,
                timelines,
                ledger,
            );
        }
        Ok(PinTicket::new_internal(sid, m.generation, m.arena, m.tier, fidx, Tracked(lease)))
    }

    /// Consume a move-only `MutTicket` and transition `Mutable -> Draining` (abort/free).
    pub fn free_mut(
        &mut self,
        ticket: MutTicket,
        write_ticket: Option<Ticket>,
        timelines: &TimelineTable,
        Ghost(id): Ghost<InstanceId>,
        Ghost(ver_id): Ghost<InstanceId>,
        Ghost(node): Ghost<NodeId>,
        Tracked(ledger): Tracked<&KnowledgeLedger>,
    ) -> (r: Result<(), MonitorError>)
        requires
            timelines.well_formed(id, node, ledger),
            old(self).well_formed(id, ver_id, node, timelines, ledger),
            old(self).valid_slot_id(ticket.slot_spec()) ==> match write_ticket {
                None => true,
                Some(wt) => match slot_base_frontier(
                    old(self).ghost_spec(ticket.slot_spec()).token.value(),
                ).last_writer {
                    None => true,
                    Some(w) => ledger.citations(node).contains(w) || (wt != Ticket::NONE
                        && timelines.ticket_covers(wt, w)),
                },
            },
        ensures
            final(self).well_formed(id, ver_id, node, timelines, ledger),
            final(self).len_spec() == old(self).len_spec(),
            match r {
                Err(_) => *final(self) == *old(self),
                Ok(()) => {
                    let sid = ticket.slot_spec();
                    &&& final(self).unchanged_except(old(self), sid)
                    &&& final(self).shares_unchanged_at(old(self), sid)
                    &&& old(self).meta_spec(sid).state == STATE_MUTABLE
                    &&& final(self).meta_spec(sid).state == STATE_DRAINING
                },
            },
    {
        proof {
            timelines.lemma_well_formed_bounds(id, node, ledger);
        }
        let sid = ticket.slot();
        let idx = sid.0 as usize;
        if idx >= self.metas.len() {
            return Err(MonitorError::InvalidSlot);
        }
        let mut m = self.metas[idx];
        if m.state != STATE_MUTABLE || m.generation != ticket.generation() {
            return Err(MonitorError::InvalidState);
        }
        if let Some(wt) = write_ticket {
            if !timelines.contains_ticket(wt) {
                return Err(MonitorError::InvalidTicket);
            }
            m.last_write_ticket = wt;
        }
        m.state = STATE_DRAINING;
        self.metas.set(idx, m);
        proof {
            Self::lemma_same_read_tickets_cover(
                old(self).metas@[idx as int],
                m,
                self.overflow@[idx as int]@,
                timelines,
            );
            self.lemma_single_slot_update_well_formed(
                old(self),
                idx as int,
                id,
                ver_id,
                node,
                timelines,
                ledger,
            );
        }
        Ok(())
    }

    fn validate_publish(
        &self,
        slot: SlotId,
        next_version: VersionId,
        timelines: &TimelineTable,
    ) -> (r: Result<(usize, SlotMeta), MonitorError>)
        requires
            timelines.bounds_ok(),
            self.valid_slot_id(slot) ==> self.meta_spec(slot).valid_tickets(timelines),
        ensures
            match r {
                Err(_) => true,
                Ok((idx, m)) => {
                    &&& idx == slot.0 as usize && idx < self.metas@.len()
                    &&& m == self.metas@[idx as int]
                    &&& m.state == STATE_SEALING
                    &&& timelines.retired(m.last_write_ticket)
                    &&& next_version.0 < u64::MAX
                },
            },
    {
        let idx = slot.0 as usize;
        if idx >= self.metas.len() {
            return Err(MonitorError::InvalidSlot);
        }
        let m = self.metas[idx];
        if m.state != STATE_SEALING {
            return Err(MonitorError::InvalidState);
        }
        if !timelines.is_retired(m.last_write_ticket) {
            return Err(MonitorError::WouldConflict);
        }
        if next_version.0 == u64::MAX {
            return Err(MonitorError::SequenceExhausted);
        }
        Ok((idx, m))
    }

    /// Transition `Sealing -> Published` once the slot's write ticket has retired & succeeded.
    pub fn publish_slot(
        &mut self,
        slot: SlotId,
        next_version: VersionId,
        timelines: &TimelineTable,
        Tracked(versions): Tracked<&mut VersionLedger>,
        Ghost(id): Ghost<InstanceId>,
        Ghost(node): Ghost<NodeId>,
        Tracked(ledger): Tracked<&KnowledgeLedger>,
    ) -> (r: Result<(ScopedKey, TierId, VersionId), MonitorError>)
        requires
            timelines.well_formed(id, node, ledger),
            old(versions).well_formed(),
            next_version.0 == old(versions).next_version,
            old(self).well_formed(id, old(versions).instance_id(), node, timelines, ledger),
            old(self).valid_slot_id(slot) && old(self).meta_spec(slot).state == STATE_SEALING ==> {
                let pw = old(self).ghost_spec(slot).pending_write.unwrap();
                timelines.retired(old(self).meta_spec(slot).last_write_ticket) ==> event_succeeded(
                    *ledger,
                    node,
                    pw.writer,
                )
            },
        ensures
            final(versions).well_formed(),
            final(versions).instance_id() == old(versions).instance_id(),
            final(self).well_formed(id, final(versions).instance_id(), node, timelines, ledger),
            final(self).len_spec() == old(self).len_spec(),
            match r {
                Err(_) => *final(self) == *old(self) && *final(versions) == *old(versions),
                Ok((k, tier, ver)) => {
                    &&& final(self).unchanged_except(old(self), slot)
                    &&& final(self).shares_unchanged_at(old(self), slot)
                    &&& old(self).meta_spec(slot).state == STATE_SEALING
                    &&& final(self).meta_spec(slot).state == STATE_PUBLISHED
                    &&& k == old(self).meta_spec(slot).key && tier == old(self).meta_spec(slot).tier
                    &&& final(self).meta_spec(slot).key == k
                    &&& final(self).meta_spec(slot).tenant == k.tenant
                    &&& final(self).meta_spec(slot).arena == k.arena
                    &&& final(self).meta_spec(slot).tier == tier
                    &&& final(self).meta_spec(slot).version == ver && ver == next_version
                    &&& final(versions).next_version == old(versions).next_version + 1
                },
            },
    {
        proof {
            timelines.lemma_well_formed_bounds(id, node, ledger);
        }
        let (idx, mut m) = match self.validate_publish(slot, next_version, timelines) {
            Ok(pair) => pair,
            Err(e) => return Err(e),
        };
        m.state = STATE_PUBLISHED;
        m.version = next_version;
        self.metas.set(idx, m);
        proof {
            broadcast use vstd::map::group_map_lemmas;

            versions.lemma_next_version_pos();
            let tracked mut g = self.ghosts.borrow_mut().tracked_remove(idx as nat);
            let pw = g.pending_write.unwrap();
            if m.last_write_ticket != Ticket::NONE {
                timelines.lemma_confirmed_implies_knows(
                    id,
                    node,
                    ledger,
                    m.last_write_ticket.timeline,
                    m.last_write_ticket.seq,
                );
            }
            let cert = pw.certify(*ledger, node);
            let tracked vb = versions.bind_fresh(next_version, cert.bytes);
            g.cert = Some(cert);
            g.version_binding = Some(vb);
            g.pending_write = None;
            self.ghosts.borrow_mut().tracked_insert(idx as nat, g);
            Self::lemma_same_read_tickets_cover(
                old(self).metas@[idx as int],
                m,
                self.overflow@[idx as int]@,
                timelines,
            );
            self.lemma_single_slot_update_well_formed(
                old(self),
                idx as int,
                id,
                versions.instance_id(),
                node,
                timelines,
                ledger,
            );
        }
        Ok((m.key, m.tier, next_version))
    }

    /// Pin a `Published` slot, lending a fresh `ShareLease` wrapped in a move-only `PinTicket`.
    pub fn pin_slot(
        &mut self,
        slot: SlotId,
        Tracked(inst): Tracked<&HistoryTokens::Instance<TransferDomain>>,
        Tracked(fresh_share): Tracked<UnusedShare>,
        Ghost(ver_id): Ghost<InstanceId>,
        Ghost(node): Ghost<NodeId>,
        Ghost(timelines): Ghost<&TimelineTable>,
        Tracked(ledger): Tracked<&KnowledgeLedger>,
    ) -> (r: Result<PinTicket, MonitorError>)
        requires
            old(self).well_formed(inst.id(), ver_id, node, timelines, ledger),
            fresh_share.instance_id() == inst.id(),
            old(self).valid_slot_id(slot) ==> !old(self).ghost_spec(
                slot,
            ).active_pin_shares.contains(fresh_share.element()) && !old(self).ghost_spec(
                slot,
            ).active_fenced_shares.contains(fresh_share.element()),
        ensures
            final(self).well_formed(inst.id(), ver_id, node, timelines, ledger),
            final(self).len_spec() == old(self).len_spec(),
            match r {
                Err(_) => *final(self) == *old(self),
                Ok(pin) => {
                    &&& final(self).unchanged_except(old(self), slot)
                    &&& final(self).catalog_fields_unchanged_at(old(self), slot)
                    &&& pin.valid_for(
                        inst.id(),
                        slot,
                        final(self).meta_spec(slot).generation,
                        final(self).slot_loc_spec(slot),
                    )
                    &&& pin.lease_spec().share() == fresh_share.element()
                    &&& final(self).meta_spec(slot).state == STATE_PUBLISHED
                    &&& final(self).meta_spec(slot).active_local_pins == old(self).meta_spec(
                        slot,
                    ).active_local_pins + 1
                    &&& final(self).ghost_spec(slot).active_pin_shares == old(self).ghost_spec(
                        slot,
                    ).active_pin_shares.insert(fresh_share.element())
                    &&& final(self).ghost_spec(slot).active_fenced_shares == old(self).ghost_spec(
                        slot,
                    ).active_fenced_shares
                },
            },
    {
        let idx = slot.0 as usize;
        if idx >= self.metas.len() {
            return Err(MonitorError::InvalidSlot);
        }
        let mut m = self.metas[idx];
        if m.state != STATE_PUBLISHED {
            return Err(MonitorError::InvalidState);
        }
        if m.active_local_pins == u32::MAX {
            return Err(MonitorError::CapacityExhausted);
        }
        m.active_local_pins = m.active_local_pins + 1;
        self.metas.set(idx, m);
        let fidx = self.frame_indices[idx];
        let tracked lease: ShareLease;
        proof {
            broadcast use vstd::map::group_map_lemmas, vstd::set::group_set_lemmas;

            let tracked mut g = self.ghosts.borrow_mut().tracked_remove(idx as nat);
            let existing = g.active_pin_shares.union(g.active_fenced_shares);
            vstd::set_lib::lemma_set_disjoint_lens(g.active_pin_shares, g.active_fenced_shares);
            let tracked (Tracked(new_tok), Tracked(sh_lease)) = lend_one_share(
                inst,
                g.token,
                fresh_share,
                existing,
            );
            g.token = new_tok;
            g.active_pin_shares = g.active_pin_shares.insert(sh_lease.share());
            assert(g.active_pin_shares.union(g.active_fenced_shares) =~= existing.insert(
                sh_lease.share(),
            ));
            self.ghosts.borrow_mut().tracked_insert(idx as nat, g);
            lease = sh_lease;
            Self::lemma_same_read_tickets_cover(
                old(self).metas@[idx as int],
                m,
                self.overflow@[idx as int]@,
                timelines,
            );
            self.lemma_single_slot_update_well_formed(
                old(self),
                idx as int,
                inst.id(),
                ver_id,
                node,
                timelines,
                ledger,
            );
        }
        Ok(PinTicket::new_internal(slot, m.generation, m.arena, m.tier, fidx, Tracked(lease)))
    }

    /// Consume a move-only `PinTicket` by value, folding its read share back into the slot.
    pub fn release_pin(
        &mut self,
        ticket: PinTicket,
        Tracked(inst): Tracked<&HistoryTokens::Instance<TransferDomain>>,
        Ghost(ver_id): Ghost<InstanceId>,
        Ghost(node): Ghost<NodeId>,
        Ghost(timelines): Ghost<&TimelineTable>,
        Tracked(ledger): Tracked<&KnowledgeLedger>,
    ) -> (r: Result<(), MonitorError>)
        requires
            old(self).well_formed(inst.id(), ver_id, node, timelines, ledger),
            old(self).valid_slot_id(ticket.slot_spec()),
            ticket.valid_for(
                inst.id(),
                ticket.slot_spec(),
                old(self).meta_spec(ticket.slot_spec()).generation,
                old(self).slot_loc_spec(ticket.slot_spec()),
            ),
            old(self).ghost_spec(ticket.slot_spec()).active_pin_shares.contains(
                ticket.lease_spec().share(),
            ),
            forall|e: TransferEvent| #[trigger]
                ticket.lease_spec().frontier().readers.contains(e) ==> ledger.citations(
                    node,
                ).contains(e) || old(self).meta_spec(ticket.slot_spec()).read_tickets_cover(
                    old(self).overflow_spec(ticket.slot_spec()),
                    timelines,
                    e,
                ),
        ensures
            final(self).well_formed(inst.id(), ver_id, node, timelines, ledger),
            final(self).unchanged_except(old(self), ticket.slot_spec()),
            final(self).catalog_fields_unchanged_at(old(self), ticket.slot_spec()),
            r is Ok,
            final(self).meta_spec(ticket.slot_spec()).active_local_pins == old(self).meta_spec(
                ticket.slot_spec(),
            ).active_local_pins - 1,
            final(self).ghost_spec(ticket.slot_spec()).active_pin_shares == old(self).ghost_spec(
                ticket.slot_spec(),
            ).active_pin_shares.remove(ticket.lease_spec().share()),
            final(self).ghost_spec(ticket.slot_spec()).active_fenced_shares == old(self).ghost_spec(
                ticket.slot_spec(),
            ).active_fenced_shares,
    {
        let sid = ticket.slot();
        let idx = sid.0 as usize;
        let mut m = self.metas[idx];
        proof {
            broadcast use vstd::set::group_set_lemmas;

            assert(self.ghosts@[idx as nat].active_pin_shares.contains(
                ticket.lease_spec().share(),
            ));
            assert(m.active_local_pins > 0);
        }
        m.active_local_pins = m.active_local_pins - 1;
        self.metas.set(idx, m);
        let tracked lease = ticket.lease_share.get();
        proof {
            broadcast use
                vstd::map::group_map_lemmas,
                vstd::iset::group_iset_lemmas,
                vstd::set::group_set_lemmas,
            ;

            let tracked mut g = self.ghosts.borrow_mut().tracked_remove(idx as nat);
            let existing = g.active_pin_shares.union(g.active_fenced_shares);
            vstd::set_lib::lemma_set_disjoint_lens(g.active_pin_shares, g.active_fenced_shares);
            let sh = lease.share();
            let tracked new_tok = give_back_one_share(inst, g.token, lease, existing);
            g.token = new_tok;
            g.active_pin_shares = g.active_pin_shares.remove(sh);
            assert(g.active_pin_shares.union(g.active_fenced_shares) =~= existing.remove(sh));
            self.ghosts.borrow_mut().tracked_insert(idx as nat, g);
            Self::lemma_same_read_tickets_cover(
                old(self).metas@[idx as int],
                m,
                self.overflow@[idx as int]@,
                timelines,
            );
            self.lemma_single_slot_update_well_formed(
                old(self),
                idx as int,
                inst.id(),
                ver_id,
                node,
                timelines,
                ledger,
            );
        }
        Ok(())
    }

    /// Record a read ticket on a pinned slot losslessly.
    pub fn record_read(
        &mut self,
        ticket: &PinTicket,
        read_ticket: Ticket,
        timelines: &TimelineTable,
        Ghost(id): Ghost<InstanceId>,
        Ghost(ver_id): Ghost<InstanceId>,
        Ghost(node): Ghost<NodeId>,
        Tracked(ledger): Tracked<&KnowledgeLedger>,
    ) -> (r: Result<(), MonitorError>)
        requires
            timelines.well_formed(id, node, ledger),
            old(self).well_formed(id, ver_id, node, timelines, ledger),
        ensures
            final(self).well_formed(id, ver_id, node, timelines, ledger),
            final(self).len_spec() == old(self).len_spec(),
            match r {
                Err(_) => *final(self) == *old(self),
                Ok(()) => {
                    let sid = ticket.slot_spec();
                    &&& final(self).unchanged_except(old(self), sid)
                    &&& final(self).shares_unchanged_at(old(self), sid)
                    &&& final(self).catalog_fields_unchanged_at(old(self), sid)
                    &&& final(self).meta_spec(sid).version == old(self).meta_spec(sid).version
                    &&& (read_ticket != Ticket::NONE ==> forall|e: TransferEvent|
                        timelines.ticket_covers(read_ticket, e)
                            ==> #[trigger] final(self).meta_spec(sid).read_tickets_cover(
                            final(self).overflow_spec(sid),
                            timelines,
                            e,
                        ))
                },
            },
    {
        proof {
            timelines.lemma_well_formed_bounds(id, node, ledger);
        }
        let sid = ticket.slot();
        let idx = sid.0 as usize;
        if idx >= self.metas.len() {
            return Err(MonitorError::InvalidSlot);
        }
        let mut m = self.metas[idx];
        if m.generation != ticket.generation() || m.active_local_pins == 0 {
            return Err(MonitorError::InvalidState);
        }
        if !timelines.contains_ticket(read_ticket) {
            return Err(MonitorError::InvalidTicket);
        }
        let mut cur_ovf = clone_u64_vec(&self.overflow[idx]);
        m.record_read_ticket(
            &mut cur_ovf,
            timelines,
            read_ticket,
            Ghost(id),
            Ghost(node),
            Tracked(ledger),
        );
        self.metas.set(idx, m);
        self.overflow.set(idx, cur_ovf);
        proof {
            self.lemma_single_slot_update_well_formed(
                old(self),
                idx as int,
                id,
                ver_id,
                node,
                timelines,
                ledger,
            );
        }
        Ok(())
    }

    /// Update a `Mutable` slot's `last_write_ticket` (for copy or RDMA pull completion).
    pub fn record_mut_write(
        &mut self,
        ticket: &MutTicket,
        write_ticket: Ticket,
        timelines: &TimelineTable,
        Ghost(id): Ghost<InstanceId>,
        Ghost(ver_id): Ghost<InstanceId>,
        Ghost(node): Ghost<NodeId>,
        Tracked(ledger): Tracked<&KnowledgeLedger>,
    ) -> (r: Result<(), MonitorError>)
        requires
            timelines.well_formed(id, node, ledger),
            old(self).well_formed(id, ver_id, node, timelines, ledger),
            old(self).valid_slot_id(ticket.slot_spec()) ==> {
                match slot_base_frontier(
                    old(self).ghost_spec(ticket.slot_spec()).token.value(),
                ).last_writer {
                    None => true,
                    Some(w) => ledger.citations(node).contains(w) || (write_ticket != Ticket::NONE
                        && timelines.ticket_covers(write_ticket, w)),
                }
            },
        ensures
            final(self).well_formed(id, ver_id, node, timelines, ledger),
            final(self).len_spec() == old(self).len_spec(),
            match r {
                Err(_) => *final(self) == *old(self),
                Ok(()) => {
                    let sid = ticket.slot_spec();
                    &&& final(self).unchanged_except(old(self), sid)
                    &&& final(self).shares_unchanged_at(old(self), sid)
                    &&& final(self).catalog_fields_unchanged_at(old(self), sid)
                    &&& final(self).meta_spec(sid).state == STATE_MUTABLE
                    &&& final(self).meta_spec(sid).last_write_ticket == write_ticket
                },
            },
    {
        proof {
            timelines.lemma_well_formed_bounds(id, node, ledger);
        }
        let sid = ticket.slot();
        let idx = sid.0 as usize;
        if idx >= self.metas.len() {
            return Err(MonitorError::InvalidSlot);
        }
        let mut m = self.metas[idx];
        if m.state != STATE_MUTABLE || m.generation != ticket.generation() {
            return Err(MonitorError::InvalidState);
        }
        if !timelines.contains_ticket(write_ticket) {
            return Err(MonitorError::InvalidTicket);
        }
        m.last_write_ticket = write_ticket;
        self.metas.set(idx, m);
        proof {
            Self::lemma_same_read_tickets_cover(
                old(self).metas@[idx as int],
                m,
                self.overflow@[idx as int]@,
                timelines,
            );
            self.lemma_single_slot_update_well_formed(
                old(self),
                idx as int,
                id,
                ver_id,
                node,
                timelines,
                ledger,
            );
        }
        Ok(())
    }

    /// Transition a `Published` slot to `Draining` (during `evict`).
    pub fn mark_draining(
        &mut self,
        slot: SlotId,
        unlink_if_pinned: bool,
        Ghost(id): Ghost<InstanceId>,
        Ghost(ver_id): Ghost<InstanceId>,
        Ghost(node): Ghost<NodeId>,
        Ghost(timelines): Ghost<&TimelineTable>,
        Tracked(ledger): Tracked<&KnowledgeLedger>,
    ) -> (r: Result<(), MonitorError>)
        requires
            old(self).well_formed(id, ver_id, node, timelines, ledger),
        ensures
            final(self).well_formed(id, ver_id, node, timelines, ledger),
            final(self).len_spec() == old(self).len_spec(),
            match r {
                Err(_) => *final(self) == *old(self),
                Ok(()) => {
                    &&& final(self).unchanged_except(old(self), slot)
                    &&& final(self).shares_unchanged_at(old(self), slot)
                    &&& old(self).meta_spec(slot).state == STATE_PUBLISHED
                    &&& final(self).meta_spec(slot).state == STATE_DRAINING
                },
            },
    {
        let idx = slot.0 as usize;
        if idx >= self.metas.len() {
            return Err(MonitorError::InvalidSlot);
        }
        let mut m = self.metas[idx];
        if m.state != STATE_PUBLISHED {
            return Err(MonitorError::InvalidState);
        }
        if !unlink_if_pinned && (m.active_local_pins > 0 || m.active_fenced_leases > 0) {
            return Err(MonitorError::SlotInUse);
        }
        m.state = STATE_DRAINING;
        self.metas.set(idx, m);
        proof {
            Self::lemma_same_read_tickets_cover(
                old(self).metas@[idx as int],
                m,
                self.overflow@[idx as int]@,
                timelines,
            );
            self.lemma_single_slot_update_well_formed(
                old(self),
                idx as int,
                id,
                ver_id,
                node,
                timelines,
                ledger,
            );
        }
        Ok(())
    }

    /// Observed Reclamation: reclaim an unreferenced, ticket-retired `Empty` or `Draining` slot.
    pub fn reclaim_slot(
        &mut self,
        slot: SlotId,
        timelines: &TimelineTable,
        Ghost(id): Ghost<InstanceId>,
        Ghost(ver_id): Ghost<InstanceId>,
        Ghost(node): Ghost<NodeId>,
        Tracked(ledger): Tracked<&KnowledgeLedger>,
    ) -> (r: Result<(), MonitorError>)
        requires
            timelines.well_formed(id, node, ledger),
            old(self).well_formed(id, ver_id, node, timelines, ledger),
        ensures
            final(self).well_formed(id, ver_id, node, timelines, ledger),
            final(self).len_spec() == old(self).len_spec(),
            match r {
                Err(_) => *final(self) == *old(self),
                Ok(()) => {
                    &&& final(self).unchanged_except(old(self), slot)
                    &&& final(self).shares_unchanged_at(old(self), slot)
                    &&& old(self).meta_spec(slot).reclaimable(
                        old(self).overflow_spec(slot),
                        timelines,
                    )
                    &&& final(self).meta_spec(slot).state == STATE_EMPTY
                    &&& final(self).meta_spec(slot).flags == 0
                    &&& final(self).meta_spec(slot).last_write_ticket == Ticket::NONE
                    &&& final(self).overflow_spec(slot).len() == 0
                },
            },
    {
        proof {
            timelines.lemma_well_formed_bounds(id, node, ledger);
        }
        let idx = slot.0 as usize;
        if idx >= self.metas.len() {
            return Err(MonitorError::InvalidSlot);
        }
        let mut m = self.metas[idx];
        if !m.is_reclaimable(self.overflow[idx].as_slice(), timelines) {
            return Err(MonitorError::SlotNotReclaimable);
        }
        if m.generation == u64::MAX {
            return Err(MonitorError::SequenceExhausted);
        }
        proof {
            lemma_reclaimable_admits_write(
                m,
                self.overflow@[idx as int]@,
                self.ghosts@[idx as nat],
                id,
                ver_id,
                node,
                timelines,
                ledger,
            );
        }
        m.state = STATE_EMPTY;
        m.flags = 0;
        m.tenant = TenantId::DEFAULT;
        m.key = ScopedKey::zero();
        m.version = VersionId::NONE;
        m.generation = m.generation + 1;
        m.last_write_ticket = Ticket::NONE;
        m.inline_read_tickets = [Ticket::NONE;4];
        self.metas.set(idx, m);
        self.overflow.set(idx, Vec::new());
        proof {
            broadcast use vstd::map::group_map_lemmas;

            let tracked mut g = self.ghosts.borrow_mut().tracked_remove(idx as nat);
            g.cert = None;
            g.version_binding = None;
            g.pending_write = None;
            self.ghosts.borrow_mut().tracked_insert(idx as nat, g);
            self.lemma_single_slot_update_well_formed(
                old(self),
                idx as int,
                id,
                ver_id,
                node,
                timelines,
                ledger,
            );
        }
        Ok(())
    }

    pub open spec fn acquired_fenced_post(
        &self,
        before: &Self,
        slot: SlotId,
        id: InstanceId,
        sh: TransferShare,
        lease: ShareLease,
        fright: FenceRight,
    ) -> bool {
        &&& self.unchanged_except(before, slot)
        &&& self.catalog_fields_unchanged_at(before, slot)
        &&& self.meta_spec(slot).version == before.meta_spec(slot).version
        &&& self.meta_spec(slot).state == STATE_PUBLISHED
        &&& self.meta_spec(slot).active_fenced_leases == before.meta_spec(slot).active_fenced_leases
            + 1
        &&& lease.well_formed() && lease.instance_id() == id && lease.loc() == self.slot_loc_spec(
            slot,
        )
        &&& lease.share() == sh && lease.frontier().readers == ISet::<TransferEvent>::empty()
        &&& fright.instance_id() == id && fright.loc() == self.slot_loc_spec(slot) && fright.share()
            == sh
        &&& self.ghost_spec(slot).active_pin_shares == before.ghost_spec(slot).active_pin_shares
        &&& self.ghost_spec(slot).active_fenced_shares == before.ghost_spec(
            slot,
        ).active_fenced_shares.insert(sh)
    }

    /// Lend a fenced read share (for RDMA MW bind) on a `Published` slot.
    pub fn acquire_fenced_share(
        &mut self,
        slot: SlotId,
        Tracked(inst): Tracked<&HistoryTokens::Instance<TransferDomain>>,
        Tracked(fresh_share): Tracked<UnusedShare>,
        Ghost(ver_id): Ghost<InstanceId>,
        Ghost(node): Ghost<NodeId>,
        Ghost(timelines): Ghost<&TimelineTable>,
        Tracked(ledger): Tracked<&KnowledgeLedger>,
    ) -> (r: Result<(Tracked<ShareLease>, Tracked<FenceRight>), MonitorError>)
        requires
            old(self).well_formed(inst.id(), ver_id, node, timelines, ledger),
            fresh_share.instance_id() == inst.id(),
            old(self).valid_slot_id(slot) ==> !old(self).ghost_spec(
                slot,
            ).active_pin_shares.contains(fresh_share.element()) && !old(self).ghost_spec(
                slot,
            ).active_fenced_shares.contains(fresh_share.element()),
        ensures
            final(self).well_formed(inst.id(), ver_id, node, timelines, ledger),
            final(self).len_spec() == old(self).len_spec(),
            match r {
                Err(_) => *final(self) == *old(self),
                Ok((lease, fright)) => final(self).acquired_fenced_post(
                    old(self),
                    slot,
                    inst.id(),
                    fresh_share.element(),
                    lease@,
                    fright@,
                ),
            },
    {
        let idx = slot.0 as usize;
        if idx >= self.metas.len() {
            return Err(MonitorError::InvalidSlot);
        }
        let mut m = self.metas[idx];
        if m.state != STATE_PUBLISHED {
            return Err(MonitorError::InvalidState);
        }
        if m.active_fenced_leases == u16::MAX {
            return Err(MonitorError::CapacityExhausted);
        }
        m.active_fenced_leases = m.active_fenced_leases + 1;
        self.metas.set(idx, m);
        let tracked lease: ShareLease;
        let tracked fright: FenceRight;
        proof {
            broadcast use vstd::map::group_map_lemmas, vstd::set::group_set_lemmas;

            let tracked mut g = self.ghosts.borrow_mut().tracked_remove(idx as nat);
            let existing = g.active_pin_shares.union(g.active_fenced_shares);
            vstd::set_lib::lemma_set_disjoint_lens(g.active_pin_shares, g.active_fenced_shares);
            let tracked (Tracked(new_tok), Tracked(sh_lease)) = lend_one_share(
                inst,
                g.token,
                fresh_share,
                existing,
            );
            let sh = sh_lease.share();
            let loc = g.slot_ref.loc;
            g.token = new_tok;
            g.active_fenced_shares = g.active_fenced_shares.insert(sh);
            assert(g.active_pin_shares.union(g.active_fenced_shares) =~= existing.insert(sh));
            self.ghosts.borrow_mut().tracked_insert(idx as nat, g);
            lease = sh_lease;
            fright = FenceRight::mint(inst.id(), loc, sh);
            Self::lemma_same_read_tickets_cover(
                old(self).metas@[idx as int],
                m,
                self.overflow@[idx as int]@,
                timelines,
            );
            self.lemma_single_slot_update_well_formed(
                old(self),
                idx as int,
                inst.id(),
                ver_id,
                node,
                timelines,
                ledger,
            );
        }
        Ok((Tracked(lease), Tracked(fright)))
    }

    /// Cooperative RDMA release: return a fenced share via `give_back`.
    pub fn release_fenced_share(
        &mut self,
        slot: SlotId,
        Tracked(inst): Tracked<&HistoryTokens::Instance<TransferDomain>>,
        Tracked(lease): Tracked<ShareLease>,
        Ghost(ver_id): Ghost<InstanceId>,
        Ghost(node): Ghost<NodeId>,
        Ghost(timelines): Ghost<&TimelineTable>,
        Tracked(ledger): Tracked<&KnowledgeLedger>,
    ) -> (r: Result<(), MonitorError>)
        requires
            old(self).well_formed(inst.id(), ver_id, node, timelines, ledger),
            old(self).valid_slot_id(slot),
            lease.well_formed(),
            lease.instance_id() == inst.id(),
            lease.loc() == old(self).slot_loc_spec(slot),
            old(self).ghost_spec(slot).active_fenced_shares.contains(lease.share()),
            forall|e: TransferEvent| #[trigger]
                lease.frontier().readers.contains(e) ==> ledger.citations(node).contains(e) || old(
                    self,
                ).meta_spec(slot).read_tickets_cover(old(self).overflow_spec(slot), timelines, e),
        ensures
            final(self).well_formed(inst.id(), ver_id, node, timelines, ledger),
            final(self).unchanged_except(old(self), slot),
            final(self).catalog_fields_unchanged_at(old(self), slot),
            r is Ok,
            final(self).meta_spec(slot).active_fenced_leases == old(self).meta_spec(
                slot,
            ).active_fenced_leases - 1,
            final(self).ghost_spec(slot).active_pin_shares == old(self).ghost_spec(
                slot,
            ).active_pin_shares,
            final(self).ghost_spec(slot).active_fenced_shares == old(self).ghost_spec(
                slot,
            ).active_fenced_shares.remove(lease.share()),
    {
        let idx = slot.0 as usize;
        let mut m = self.metas[idx];
        proof {
            broadcast use vstd::set::group_set_lemmas;

            assert(self.ghosts@[idx as nat].active_fenced_shares.contains(lease.share()));
            assert(m.active_fenced_leases > 0);
        }
        m.active_fenced_leases = m.active_fenced_leases - 1;
        self.metas.set(idx, m);
        proof {
            broadcast use
                vstd::map::group_map_lemmas,
                vstd::iset::group_iset_lemmas,
                vstd::set::group_set_lemmas,
            ;

            let tracked mut g = self.ghosts.borrow_mut().tracked_remove(idx as nat);
            let existing = g.active_pin_shares.union(g.active_fenced_shares);
            vstd::set_lib::lemma_set_disjoint_lens(g.active_pin_shares, g.active_fenced_shares);
            let sh = lease.share();
            let tracked new_tok = give_back_one_share(inst, g.token, lease, existing);
            g.token = new_tok;
            g.active_fenced_shares = g.active_fenced_shares.remove(sh);
            assert(g.active_pin_shares.union(g.active_fenced_shares) =~= existing.remove(sh));
            self.ghosts.borrow_mut().tracked_insert(idx as nat, g);
            Self::lemma_same_read_tickets_cover(
                old(self).metas@[idx as int],
                m,
                self.overflow@[idx as int]@,
                timelines,
            );
            self.lemma_single_slot_update_well_formed(
                old(self),
                idx as int,
                inst.id(),
                ver_id,
                node,
                timelines,
                ledger,
            );
        }
        Ok(())
    }

    pub open spec fn fenced_share_removed_post(
        &self,
        before: &Self,
        slot: SlotId,
        sh: TransferShare,
    ) -> bool {
        &&& self.unchanged_except(before, slot)
        &&& self.catalog_fields_unchanged_at(before, slot)
        &&& self.meta_spec(slot).active_fenced_leases == before.meta_spec(slot).active_fenced_leases
            - 1
        &&& self.ghost_spec(slot).active_pin_shares == before.ghost_spec(slot).active_pin_shares
        &&& self.ghost_spec(slot).active_fenced_shares == before.ghost_spec(
            slot,
        ).active_fenced_shares.remove(sh)
    }

    /// Unilateral IBTA Option-A fenced revocation: consumes `FenceRight`, mints
    /// `RevokedToken` into `ledger`, and decrements `active_fenced_leases`.
    pub fn revoke_fenced_share(
        &mut self,
        slot: SlotId,
        Tracked(inst): Tracked<&HistoryTokens::Instance<TransferDomain>>,
        Tracked(fence_right): Tracked<FenceRight>,
        Tracked(unused_fence): Tracked<UnusedEvent>,
        Tracked(fence_knows): Tracked<Knows>,
        Tracked(ledger): Tracked<&mut KnowledgeLedger>,
        Ghost(ver_id): Ghost<InstanceId>,
        Ghost(node): Ghost<NodeId>,
        Ghost(timelines): Ghost<&TimelineTable>,
    ) -> (r: Result<(), MonitorError>)
        requires
            old(ledger).valid(inst.id(), node),
            old(self).well_formed(inst.id(), ver_id, node, timelines, old(ledger)),
            old(self).valid_slot_id(slot),
            fence_right.instance_id() == inst.id(),
            fence_right.loc() == old(self).slot_loc_spec(slot),
            unused_fence.instance_id() == inst.id(),
            fence_knows.instance_id() == inst.id(),
            fence_knows.set().contains((node, unused_fence.element())),
            old(self).ghost_spec(slot).active_fenced_shares.contains(fence_right.share()),
        ensures
            final(ledger).valid(inst.id(), node),
            final(ledger).extends(*old(ledger)),
            final(ledger).revoked.dom().contains((fence_right.loc(), fence_right.share())),
            final(ledger).revoked.map()[(fence_right.loc(), fence_right.share())]
                == unused_fence.element(),
            forall|e: TransferEvent| #[trigger]
                final(ledger).submitted.dom().contains(e) && !old(ledger).submitted.dom().contains(
                    e,
                ) ==> final(ledger).submitted.map()[e].access.writes == ISet::<SlotLoc>::empty(),
            final(self).well_formed(inst.id(), ver_id, node, timelines, final(ledger)),
            final(self).fenced_share_removed_post(old(self), slot, fence_right.share()),
            r is Ok,
    {
        let idx = slot.0 as usize;
        let mut m = self.metas[idx];
        proof {
            broadcast use vstd::set::group_set_lemmas;

            assert(self.ghosts@[idx as nat].active_fenced_shares.contains(fence_right.share()));
            assert(m.active_fenced_leases > 0);
        }
        m.active_fenced_leases = m.active_fenced_leases - 1;
        self.metas.set(idx, m);
        proof {
            let ghost l0 = *ledger;
            broadcast use
                vstd::map::group_map_lemmas,
                vstd::iset::group_iset_lemmas,
                vstd::set::group_set_lemmas,
            ;

            let tracked mut g = self.ghosts.borrow_mut().tracked_remove(idx as nat);
            let existing = g.active_pin_shares.union(g.active_fenced_shares);
            vstd::set_lib::lemma_set_disjoint_lens(g.active_pin_shares, g.active_fenced_shares);
            let sh = fence_right.share();
            let tracked new_tok = revoke_one_share(
                inst,
                g.token,
                fence_right,
                unused_fence,
                existing,
                ledger,
                fence_knows,
                node,
            );
            g.token = new_tok;
            g.active_fenced_shares = g.active_fenced_shares.remove(sh);
            assert(g.active_pin_shares.union(g.active_fenced_shares) =~= existing.remove(sh));
            self.ghosts.borrow_mut().tracked_insert(idx as nat, g);
            KnowledgeLedger::lemma_extends_citations(l0, *ledger, node);
            Self::lemma_same_read_tickets_cover(
                old(self).metas@[idx as int],
                m,
                self.overflow@[idx as int]@,
                timelines,
            );
            self.lemma_revoke_update_well_formed(
                old(self),
                idx as int,
                inst.id(),
                ver_id,
                node,
                timelines,
                &l0,
                ledger,
            );
        }
        Ok(())
    }

    closed spec fn revoked_slot_shape(&self, before: &Self, idx: int) -> bool {
        &&& 0 <= idx < before.metas@.len()
        &&& self.metas@.len() == before.metas@.len()
        &&& self.overflow@ == before.overflow@
        &&& self.frame_indices@ == before.frame_indices@
        &&& self.ghosts@.dom() == before.ghosts@.dom()
        &&& forall|j: int|
            #![trigger self.metas@[j]]
            #![trigger self.ghosts@[j as nat]]
            0 <= j < self.metas@.len() && j != idx ==> self.metas@[j] == before.metas@[j]
                && self.ghosts@[j as nat] == before.ghosts@[j as nat]
        &&& self.metas@[idx].flags == before.metas@[idx].flags
        &&& self.metas@[idx].inline_read_tickets == before.metas@[idx].inline_read_tickets
        &&& self.ghosts@[idx as nat].slot_ref == before.ghosts@[idx as nat].slot_ref
        &&& self.ghosts@[idx as nat].cert == before.ghosts@[idx as nat].cert
        &&& self.ghosts@[idx as nat].pending_write == before.ghosts@[idx as nat].pending_write
        &&& self.ghosts@[idx as nat].version_binding == before.ghosts@[idx as nat].version_binding
        &&& self.metas@[idx].state == before.metas@[idx].state
        &&& self.metas@[idx].generation == before.metas@[idx].generation
        &&& self.metas@[idx].tenant == before.metas@[idx].tenant
        &&& self.metas@[idx].arena == before.metas@[idx].arena
        &&& self.metas@[idx].key == before.metas@[idx].key
        &&& self.metas@[idx].version == before.metas@[idx].version
        &&& self.metas@[idx].last_write_ticket == before.metas@[idx].last_write_ticket
        &&& self.metas@[idx].active_local_pins == before.metas@[idx].active_local_pins
        &&& self.metas@[idx].active_fenced_leases <= before.metas@[idx].active_fenced_leases
    }

    proof fn lemma_revoked_disjoint_locs(
        &self,
        before: &Self,
        idx: int,
        id: InstanceId,
        ver_id: InstanceId,
        node: NodeId,
        timelines: &TimelineTable,
        l0: &KnowledgeLedger,
    )
        requires
            before.well_formed(id, ver_id, node, timelines, l0),
            self.revoked_slot_shape(before, idx),
        ensures
            forall|a: nat, b: nat|
                a < self.metas@.len() && b < self.metas@.len() && a != b
                    ==> #[trigger] self.ghosts@[a].slot_ref.loc
                    != #[trigger] self.ghosts@[b].slot_ref.loc,
    {
        assert forall|a: nat, b: nat|
            a < self.metas@.len() && b < self.metas@.len() && a
                != b implies #[trigger] self.ghosts@[a].slot_ref.loc
            != #[trigger] self.ghosts@[b].slot_ref.loc by {
            if a != idx as nat {
                assert(self.metas@[a as int] == before.metas@[a as int] && self.ghosts@[a]
                    == before.ghosts@[a]);
            }
            if b != idx as nat {
                assert(self.metas@[b as int] == before.metas@[b as int] && self.ghosts@[b]
                    == before.ghosts@[b]);
            }
            assert(self.ghosts@[a].slot_ref.loc == before.ghosts@[a].slot_ref.loc);
            assert(self.ghosts@[b].slot_ref.loc == before.ghosts@[b].slot_ref.loc);
        }
    }

    proof fn lemma_revoke_update_well_formed(
        &self,
        before: &Self,
        idx: int,
        id: InstanceId,
        ver_id: InstanceId,
        node: NodeId,
        timelines: &TimelineTable,
        l0: &KnowledgeLedger,
        ledger: &KnowledgeLedger,
    )
        requires
            l0.valid(id, node),
            ledger.valid(id, node),
            ledger.extends(*l0),
            forall|e: TransferEvent| #[trigger]
                ledger.submitted.dom().contains(e) && !l0.submitted.dom().contains(e)
                    ==> ledger.submitted.map()[e].access.writes == ISet::<SlotLoc>::empty(),
            before.well_formed(id, ver_id, node, timelines, l0),
            self.revoked_slot_shape(before, idx),
            slot_shares_match(self.metas@[idx], self.ghosts@[idx as nat]),
            self.ghosts@[idx as nat].token.well_formed(),
            self.ghosts@[idx as nat].token.instance_id() == id,
            self.ghosts@[idx as nat].token.loc() == self.ghosts@[idx as nat].slot_ref.loc,
            slot_frontier_accounted(
                self.metas@[idx],
                self.overflow@[idx]@,
                self.ghosts@[idx as nat],
                timelines,
                node,
                ledger,
            ),
        ensures
            self.well_formed(id, ver_id, node, timelines, ledger),
    {
        broadcast use vstd::iset::group_iset_lemmas;

        assert forall|j: int|
            #![trigger self.metas@[j]]
            #![trigger self.overflow@[j]]
            #![trigger self.ghosts@[j as nat]]
            0 <= j < self.metas@.len() implies slot_well_formed(
            self.metas@[j],
            self.overflow@[j]@,
            self.ghosts@[j as nat],
            id,
            ver_id,
            node,
            timelines,
            ledger,
        ) by {
            if j != idx {
                assert(before.metas@[j] == self.metas@[j] && before.ghosts@[j as nat]
                    == self.ghosts@[j as nat]);
                Self::lemma_preserve_one_slot_monotone(
                    self.metas@[j],
                    self.overflow@[j]@,
                    self.ghosts@[j as nat],
                    id,
                    ver_id,
                    node,
                    timelines,
                    timelines,
                    l0,
                    ledger,
                );
            } else {
                KnowledgeLedger::lemma_extends_citations(*l0, *ledger, node);
                Self::lemma_same_read_tickets_cover(
                    before.metas@[idx],
                    self.metas@[idx],
                    self.overflow@[idx]@,
                    timelines,
                );
                if self.metas@[idx].state == STATE_PUBLISHED {
                    replica_survives_disjoint_writes(
                        *l0,
                        *ledger,
                        node,
                        self.ghosts@[idx as nat].cert.unwrap(),
                    );
                }
                if self.metas@[idx].state == STATE_SEALING {
                    self.ghosts@[idx as nat].pending_write.unwrap().preserve(*l0, *ledger, node);
                }
            }
        }
        self.lemma_revoked_disjoint_locs(before, idx, id, ver_id, node, timelines, l0);
    }
}

fn clone_u64_vec(src: &Vec<u64>) -> (dst: Vec<u64>)
    ensures
        dst@ == src@,
{
    let mut dst = Vec::new();
    let len = src.len();
    let mut i: usize = 0;
    while i < len
        invariant
            i <= len,
            len == src@.len(),
            dst@.len() == i,
            forall|j: int| 0 <= j < i ==> dst@[j] == src@[j],
        decreases len - i,
    {
        dst.push(src[i]);
        i += 1;
    }
    assert(dst@ =~= src@);
    dst
}

} // verus!
