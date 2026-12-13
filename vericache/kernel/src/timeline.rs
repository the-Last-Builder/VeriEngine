//! Timeline table with 64-bit out-of-order completion bitmaps and
//! generation-refcounted event fence table.
use crate::provenance::{KnowledgeLedger, Knows, Submitted};
use crate::types::{
    MonitorError, Ticket, MAX_FENCES, MAX_TICKET_SEQ, MAX_TIMELINES, WINDOW_CAPACITY,
};
use vericache_tokens::storage_domain::{DeviceId, NodeId, TransferEvent};
use vstd::prelude::*;
use vstd::tokens::InstanceId;
#[cfg(verus_only)]
use vstd::tokens::KeyValueToken;

verus! {

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TimelineKind {
    HostVirtual,
    CudaStream { device: DeviceId },
    IoUring,
    RdmaQp { peer_node: NodeId },
}

impl TimelineKind {
    pub open spec fn is_fifo(self) -> bool {
        self is HostVirtual || self is CudaStream
    }

    pub open spec fn event_source(
        self,
        timeline: u16,
    ) -> vericache_tokens::storage_domain::EventSource {
        match self {
            TimelineKind::HostVirtual => vericache_tokens::storage_domain::EventSourceKind::host().source(
            timeline as nat),
            TimelineKind::CudaStream {
                ..
            } => vericache_tokens::storage_domain::EventSourceKind::cuda_stream().source(
                timeline as nat,
            ),
            TimelineKind::IoUring => vericache_tokens::storage_domain::EventSourceKind::io_uring().source(
            timeline as nat),
            TimelineKind::RdmaQp {
                ..
            } => vericache_tokens::storage_domain::EventSourceKind::rdma_qp().source(
                timeline as nat,
            ),
        }
    }

    pub fn is_fifo_exec(self) -> (b: bool)
        ensures
            b == self.is_fifo(),
    {
        match self {
            TimelineKind::HostVirtual | TimelineKind::CudaStream { .. } => true,
            TimelineKind::IoUring | TimelineKind::RdmaQp { .. } => false,
        }
    }
}

// ---------------------------------------------------------------------------
// 64-bit Out-of-Order Completion Window
// ---------------------------------------------------------------------------
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompletionWindow {
    bits: u64,
}

spec fn u64_bit(word: u64, bit: int) -> bool {
    0 <= bit < 64 && (((word >> (bit as u64)) & 1u64) == 1u64)
}

proof fn lemma_zero_bits(b: u64)
    requires
        b < 64,
    ensures
        ((0u64 >> b) & 1u64) == 0u64,
{
    assert(((0u64 >> b) & 1u64) == 0u64) by (bit_vector)
        requires
            b < 64,
    ;
}

proof fn lemma_or_bit(word: u64, pos: u64, b: u64)
    requires
        pos < 64,
        b < 64,
    ensures
        ((((word | (1u64 << pos)) >> b) & 1u64) == 1u64) == ((((word >> b) & 1u64) == 1u64) || b
            == pos),
{
    assert(((((word | (1u64 << pos)) >> b) & 1u64) == 1u64) == ((((word >> b) & 1u64) == 1u64) || b
        == pos)) by (bit_vector)
        requires
            pos < 64,
            b < 64,
    ;
}

proof fn lemma_shr_bit(word: u64, dist: u64, b: u64)
    requires
        dist < 64,
        b < 64,
    ensures
        ((((word >> dist) >> b) & 1u64) == 1u64) == (b + dist < 64 && (((word >> ((b
            + dist) as u64)) & 1u64) == 1u64)),
{
    assert(((((word >> dist) >> b) & 1u64) == 1u64) == (b + dist < 64 && (((word >> ((b
        + dist) as u64)) & 1u64) == 1u64))) by (bit_vector)
        requires
            dist < 64,
            b < 64,
    ;
}

impl CompletionWindow {
    #[verifier::opaque]
    pub closed spec fn bit_set(self, offset: int) -> bool {
        u64_bit(self.bits, offset)
    }

    pub proof fn lemma_bit_set_bounds(self, offset: int)
        requires
            self.bit_set(offset),
        ensures
            0 <= offset < WINDOW_CAPACITY,
    {
        reveal(CompletionWindow::bit_set);
    }

    pub open spec fn well_formed(self) -> bool {
        !self.bit_set(0)
    }

    pub fn new() -> (w: Self)
        ensures
            w.well_formed(),
            forall|i: int| !#[trigger] w.bit_set(i),
    {
        proof {
            reveal(CompletionWindow::bit_set);
            assert forall|i: int| !#[trigger] u64_bit(0u64, i) by {
                if 0 <= i < 64 {
                    lemma_zero_bits(i as u64);
                }
            }
        }
        Self { bits: 0 }
    }

    pub fn mark(&mut self, offset: u64)
        requires
            offset < WINDOW_CAPACITY,
        ensures
            forall|i: int| #[trigger]
                final(self).bit_set(i) == (old(self).bit_set(i) || i == offset),
    {
        let word = self.bits;
        self.bits = word | (1u64 << offset);
        proof {
            reveal(CompletionWindow::bit_set);
            assert forall|i: int| #[trigger]
                self.bit_set(i) == (old(self).bit_set(i) || i == offset) by {
                if 0 <= i < 64 {
                    lemma_or_bit(word, offset, i as u64);
                }
            }
        }
    }

    pub fn prefix_ones(&self) -> (n: u64)
        ensures
            n <= WINDOW_CAPACITY,
            !self.bit_set(n as int),
            forall|i: int| 0 <= i < n ==> #[trigger] self.bit_set(i),
    {
        let n = self.bits.trailing_ones() as u64;
        proof {
            reveal(CompletionWindow::bit_set);
            vstd::std_specs::bits::axiom_u64_trailing_ones(self.bits);
        }
        n
    }

    pub fn shift_right(&mut self, dist: u64)
        ensures
            forall|i: int|
                0 <= i ==> #[trigger] final(self).bit_set(i) == old(self).bit_set(i + dist),
    {
        let word = self.bits;
        if dist >= 64 {
            self.bits = 0;
            proof {
                reveal(CompletionWindow::bit_set);
                assert forall|i: int| 0 <= i implies #[trigger] self.bit_set(i) == old(
                    self,
                ).bit_set(i + dist) by {
                    if i < 64 {
                        lemma_zero_bits(i as u64);
                    }
                }
            }
        } else {
            self.bits = word >> dist;
            proof {
                reveal(CompletionWindow::bit_set);
                assert forall|i: int| 0 <= i implies #[trigger] self.bit_set(i) == old(
                    self,
                ).bit_set(i + dist) by {
                    if i < 64 {
                        lemma_shr_bit(word, dist, i as u64);
                    }
                }
            }
        }
    }

    pub fn mark_and_advance(&mut self, confirmed: &mut u64, completed_seq: u64) -> (advanced: u64)
        requires
            old(self).well_formed(),
            *old(confirmed) <= u64::MAX - WINDOW_CAPACITY,
            *old(confirmed) < completed_seq <= *old(confirmed) + WINDOW_CAPACITY,
        ensures
            final(self).well_formed(),
            advanced <= WINDOW_CAPACITY,
            *final(confirmed) == *old(confirmed) + advanced,
            forall|i: int|
                0 <= i < advanced ==> #[trigger] old(self).bit_set(i) || *old(confirmed) + 1 + i
                    == completed_seq,
            forall|i: int|
                0 <= i ==> #[trigger] final(self).bit_set(i) == (old(self).bit_set(i + advanced)
                    || *final(confirmed) + 1 + i == completed_seq),
    {
        let offset = completed_seq - *confirmed - 1;
        self.mark(offset);
        let n = self.prefix_ones();
        assert forall|i: int| 0 <= i < n implies #[trigger] old(self).bit_set(i) || *confirmed + 1
            + i == completed_seq by {
            assert(self.bit_set(i));
        }
        if n > 0 {
            self.shift_right(n);
            *confirmed = *confirmed + n;
        }
        n
    }
}

// ---------------------------------------------------------------------------
// TimelineTable
// ---------------------------------------------------------------------------
pub struct TimelineTable {
    confirmed_seq: Vec<u64>,
    next_seq: Vec<u64>,
    kinds: Vec<TimelineKind>,
    windows: Vec<CompletionWindow>,
    events: Ghost<Map<(u16, u64), TransferEvent>>,
}

impl TimelineTable {
    pub closed spec fn count_spec(&self) -> nat {
        self.kinds@.len()
    }

    pub closed spec fn confirmed_seq_spec(&self, t: u16) -> u64 {
        self.confirmed_seq@[t as int]
    }

    pub closed spec fn next_seq_spec(&self, t: u16) -> u64 {
        self.next_seq@[t as int]
    }

    pub closed spec fn kind_spec(&self, t: u16) -> TimelineKind {
        self.kinds@[t as int]
    }

    pub closed spec fn event_at_spec(&self, t: u16, s: u64) -> TransferEvent {
        self.events@[(t, s)]
    }

    pub open spec fn issued(&self, t: u16, s: u64) -> bool {
        (t as usize) < self.count_spec() && 1 <= s && s < self.next_seq_spec(t)
    }

    pub open spec fn valid_ticket(&self, k: Ticket) -> bool {
        k == Ticket::NONE || self.issued(k.timeline, k.seq)
    }

    pub open spec fn retired(&self, k: Ticket) -> bool {
        k == Ticket::NONE || ((k.timeline as usize) < self.count_spec() && k.seq
            <= self.confirmed_seq_spec(k.timeline))
    }

    pub open spec fn ticket_covers(&self, k: Ticket, e: TransferEvent) -> bool {
        k != Ticket::NONE && exists|s: u64|
            1 <= s <= k.seq && #[trigger] self.event_at_spec(k.timeline, s) == e
    }

    pub open spec fn prefix_in(&self, t: u16, through: u64, events: ISet<TransferEvent>) -> bool {
        forall|s: u64| 1 <= s <= through ==> events.contains(#[trigger] self.event_at_spec(t, s))
    }

    pub open spec fn prefix_events(&self, t: u16) -> ISet<TransferEvent> {
        ISet::new(
            |e: TransferEvent| exists|s: u64| self.issued(t, s) && self.event_at_spec(t, s) == e,
        )
    }

    pub open spec fn observed(&self, t: u16, s: u64, node: NodeId, knows: Knows) -> bool {
        knows.set().contains((node, self.event_at_spec(t, s)))
    }

    pub closed spec fn bounds_ok(&self) -> bool {
        &&& self.kinds@.len() <= MAX_TIMELINES
        &&& self.confirmed_seq@.len() == self.kinds@.len()
        &&& self.next_seq@.len() == self.kinds@.len()
        &&& self.windows@.len() == self.kinds@.len()
        &&& forall|i: int|
            0 <= i < self.kinds@.len() ==> 1 <= #[trigger] self.next_seq@[i] <= MAX_TICKET_SEQ + 1
                && self.confirmed_seq@[i] < self.next_seq@[i] && self.windows@[i].well_formed()
    }

    pub closed spec fn well_formed(
        &self,
        id: InstanceId,
        node: NodeId,
        ledger: &KnowledgeLedger,
    ) -> bool {
        &&& self.bounds_ok()
        &&& ledger.valid(id, node)
        &&& forall|t: u16, s: u64|
            self.issued(t, s) ==> #[trigger] self.events@.contains_key((t, s))
        &&& forall|t: u16, s: u64|
            self.issued(t, s) ==> ledger.submitted.dom().contains(#[trigger] self.events@[(t, s)])
        &&& forall|t: u16, s: u64|
            (t as usize) < self.kinds@.len() && 1 <= s <= self.confirmed_seq@[t as int]
                ==> #[trigger] self.observed(t, s, node, ledger.knows)
        &&& forall|t: u16, i: int|
            (t as usize) < self.kinds@.len() && #[trigger] self.windows@[t as int].bit_set(i) ==> {
                let s = (self.confirmed_seq@[t as int] + 1 + i) as u64;
                self.issued(t, s) && self.observed(t, s, node, ledger.knows)
            }
    }

    pub proof fn lemma_bounds_props(&self, t: u16)
        requires
            self.bounds_ok(),
            (t as usize) < self.count_spec(),
        ensures
            self.count_spec() <= MAX_TIMELINES,
            1 <= self.next_seq_spec(t) <= MAX_TICKET_SEQ + 1,
            self.confirmed_seq_spec(t) < self.next_seq_spec(t),
    {
    }

    pub proof fn lemma_count_bounded(&self)
        requires
            self.bounds_ok(),
        ensures
            self.count_spec() <= MAX_TIMELINES,
    {
    }

    pub proof fn lemma_well_formed_bounds(
        &self,
        id: InstanceId,
        node: NodeId,
        ledger: &KnowledgeLedger,
    )
        requires
            self.well_formed(id, node, ledger),
        ensures
            self.bounds_ok(),
            ledger.valid(id, node),
    {
    }

    pub proof fn lemma_issued_in_submitted(
        &self,
        id: InstanceId,
        node: NodeId,
        ledger: &KnowledgeLedger,
        t: u16,
        s: u64,
    )
        requires
            self.well_formed(id, node, ledger),
            self.issued(t, s),
        ensures
            ledger.submitted.dom().contains(self.event_at_spec(t, s)),
    {
    }

    pub proof fn lemma_prefix_events_in_submitted(
        &self,
        id: InstanceId,
        node: NodeId,
        ledger: &KnowledgeLedger,
        t: u16,
    )
        requires
            self.well_formed(id, node, ledger),
        ensures
            self.prefix_events(t).subset_of(ledger.submitted.dom()),
    {
        broadcast use vstd::iset::group_iset_lemmas;

        assert forall|e: TransferEvent| #[trigger]
            self.prefix_events(t).contains(e) implies ledger.submitted.dom().contains(e) by {
            let s = choose|s: u64| self.issued(t, s) && self.event_at_spec(t, s) == e;
            assert(self.issued(t, s));
        }
    }

    pub proof fn lemma_confirmed_implies_knows(
        &self,
        id: InstanceId,
        node: NodeId,
        ledger: &KnowledgeLedger,
        t: u16,
        s: u64,
    )
        requires
            self.well_formed(id, node, ledger),
            (t as usize) < self.count_spec(),
            1 <= s <= self.confirmed_seq_spec(t),
        ensures
            self.issued(t, s),
            ledger.submitted.dom().contains(self.event_at_spec(t, s)),
            ledger.knows.set().contains((node, self.event_at_spec(t, s))),
            ledger.citations(node).contains(self.event_at_spec(t, s)),
    {
        broadcast use vstd::iset::group_iset_lemmas;

        assert(self.issued(t, s));
        assert(self.events@.contains_key((t, s)));
        assert(self.observed(t, s, node, ledger.knows));
    }

    pub proof fn lemma_retired_ticket_covers_known(
        &self,
        id: InstanceId,
        node: NodeId,
        ledger: &KnowledgeLedger,
        k: Ticket,
        e: TransferEvent,
    )
        requires
            self.well_formed(id, node, ledger),
            self.valid_ticket(k),
            self.retired(k),
            self.ticket_covers(k, e),
        ensures
            ledger.citations(node).contains(e),
    {
        let s = choose|s: u64| 1 <= s <= k.seq && #[trigger] self.event_at_spec(k.timeline, s) == e;
        self.lemma_confirmed_implies_knows(id, node, ledger, k.timeline, s);
    }

    pub proof fn lemma_well_formed_ledger_extends(
        &self,
        id: InstanceId,
        node: NodeId,
        earlier: &KnowledgeLedger,
        later: &KnowledgeLedger,
    )
        requires
            self.well_formed(id, node, earlier),
            later.valid(id, node),
            later.extends(*earlier),
        ensures
            self.well_formed(id, node, later),
    {
        broadcast use vstd::imap::group_imap_lemmas, vstd::iset::group_iset_lemmas;

        assert forall|t: u16, s: u64| self.issued(t, s) implies later.submitted.dom().contains(
            #[trigger] self.events@[(t, s)],
        ) by {
            let ev = self.events@[(t, s)];
            assert(earlier.submitted.dom().contains(ev));
            assert(later.submitted.map().dom().contains(ev));
        }
        assert forall|t: u16, s: u64|
            (t as usize) < self.kinds@.len() && 1 <= s
                <= self.confirmed_seq@[t as int] implies #[trigger] self.observed(
            t,
            s,
            node,
            later.knows,
        ) by {
            assert(self.observed(t, s, node, earlier.knows));
            assert(later.knows.set().contains((node, self.event_at_spec(t, s))));
        }
        assert forall|t: u16, i: int|
            (t as usize) < self.kinds@.len() && #[trigger] self.windows@[t as int].bit_set(
                i,
            ) implies {
            let s = (self.confirmed_seq@[t as int] + 1 + i) as u64;
            self.issued(t, s) && self.observed(t, s, node, later.knows)
        } by {
            self.windows@[t as int].lemma_bit_set_bounds(i);
            let s = (self.confirmed_seq@[t as int] + 1 + i) as u64;
            assert(self.issued(t, s));
            assert(self.observed(t, s, node, earlier.knows));
            assert(later.knows.set().contains((node, self.event_at_spec(t, s))));
        }
    }

    pub fn new() -> (r: Self)
        ensures
            r.bounds_ok(),
            r.count_spec() == 0,
            forall|id: InstanceId, node: NodeId, ledger: &KnowledgeLedger|
                ledger.valid(id, node) ==> #[trigger] r.well_formed(id, node, ledger),
    {
        Self {
            confirmed_seq: Vec::new(),
            next_seq: Vec::new(),
            kinds: Vec::new(),
            windows: Vec::new(),
            events: Ghost(Map::empty()),
        }
    }

    pub fn count(&self) -> (n: usize)
        ensures
            n == self.count_spec(),
    {
        self.kinds.len()
    }

    pub fn kind(&self, t: u16) -> (k: Option<TimelineKind>)
        ensures
            (t as usize) < self.count_spec() ==> k == Some(self.kind_spec(t)),
            (t as usize) >= self.count_spec() ==> k is None,
    {
        let idx = t as usize;
        if idx < self.kinds.len() {
            Some(self.kinds[idx])
        } else {
            None
        }
    }

    pub fn confirmed_seq(&self, t: u16) -> (s: Option<u64>)
        requires
            self.bounds_ok(),
        ensures
            (t as usize) < self.count_spec() ==> s == Some(self.confirmed_seq_spec(t)),
            (t as usize) >= self.count_spec() ==> s is None,
    {
        let idx = t as usize;
        if idx < self.confirmed_seq.len() {
            Some(self.confirmed_seq[idx])
        } else {
            None
        }
    }

    pub fn next_seq(&self, t: u16) -> (s: Option<u64>)
        requires
            self.bounds_ok(),
        ensures
            (t as usize) < self.count_spec() ==> s == Some(self.next_seq_spec(t)),
            (t as usize) >= self.count_spec() ==> s is None,
    {
        let idx = t as usize;
        if idx < self.next_seq.len() {
            Some(self.next_seq[idx])
        } else {
            None
        }
    }

    pub fn contains_ticket(&self, k: Ticket) -> (ok: bool)
        requires
            self.bounds_ok(),
        ensures
            ok == self.valid_ticket(k),
    {
        if k.is_none() {
            return true;
        }
        let idx = k.timeline as usize;
        idx < self.kinds.len() && k.seq >= 1 && k.seq < self.next_seq[idx]
    }

    pub fn is_retired(&self, k: Ticket) -> (ok: bool)
        requires
            self.bounds_ok(),
        ensures
            ok == (self.valid_ticket(k) && self.retired(k)),
    {
        if k.is_none() {
            return true;
        }
        let idx = k.timeline as usize;
        idx < self.kinds.len() && k.seq >= 1 && k.seq < self.next_seq[idx] && k.seq
            <= self.confirmed_seq[idx]
    }

    pub fn register_timeline(
        &mut self,
        kind: TimelineKind,
        Ghost(id): Ghost<InstanceId>,
        Ghost(node): Ghost<NodeId>,
        Tracked(ledger): Tracked<&KnowledgeLedger>,
    ) -> (r: Result<u16, MonitorError>)
        requires
            old(self).well_formed(id, node, ledger),
        ensures
            final(self).well_formed(id, node, ledger),
            timelines_monotone(old(self), final(self)),
            match r {
                Err(_) => *final(self) == *old(self) && old(self).count_spec() == MAX_TIMELINES,
                Ok(t) => t as usize == old(self).count_spec() && final(self).count_spec() == old(
                    self,
                ).count_spec() + 1 && final(self).kind_spec(t) == kind && final(self).next_seq_spec(
                    t,
                ) == 1 && final(self).confirmed_seq_spec(t) == 0,
            },
    {
        let idx = self.kinds.len();
        if idx >= MAX_TIMELINES {
            return Err(MonitorError::CapacityExhausted);
        }
        self.kinds.push(kind);
        self.confirmed_seq.push(0);
        self.next_seq.push(1);
        self.windows.push(CompletionWindow::new());
        proof {
            assert forall|t: u16, s: u64|
                self.issued(t, s) implies #[trigger] self.events@.contains_key((t, s))
                && ledger.submitted.dom().contains(self.events@[(t, s)]) by {
                assert((t as usize) < old(self).kinds@.len());
                assert(old(self).issued(t, s));
                assert(old(self).events@.contains_key((t, s)));
            }
            assert forall|t: u16, s: u64|
                (t as usize) < self.kinds@.len() && 1 <= s
                    <= self.confirmed_seq@[t as int] implies #[trigger] self.observed(
                t,
                s,
                node,
                ledger.knows,
            ) by {
                assert((t as usize) < old(self).kinds@.len());
                assert(old(self).observed(t, s, node, ledger.knows));
            }
            assert forall|t: u16, i: int|
                (t as usize) < self.kinds@.len() && #[trigger] self.windows@[t as int].bit_set(
                    i,
                ) implies {
                let s = (self.confirmed_seq@[t as int] + 1 + i) as u64;
                self.issued(t, s) && self.observed(t, s, node, ledger.knows)
            } by {
                assert((t as usize) < old(self).kinds@.len());
                assert(old(self).windows@[t as int].bit_set(i));
            }
        }
        Ok(idx as u16)
    }

    pub fn issue_ticket(
        &mut self,
        t: u16,
        Ghost(event): Ghost<TransferEvent>,
        Tracked(receipt): Tracked<Submitted>,
        Tracked(ledger): Tracked<&mut KnowledgeLedger>,
        Ghost(node): Ghost<NodeId>,
    ) -> (r: Result<Ticket, MonitorError>)
        requires
            old(self).well_formed(receipt.instance_id(), node, old(ledger)),
            receipt.key() == event,
        ensures
            final(self).well_formed(receipt.instance_id(), node, final(ledger)),
            final(self).count_spec() == old(self).count_spec(),
            timelines_monotone(old(self), final(self)),
            final(ledger).extends(*old(ledger)),
            match r {
                Err(_) => *final(self) == *old(self) && *final(ledger) == *old(ledger) && ((
                t as usize) >= old(self).count_spec() || old(self).next_seq_spec(t)
                    > MAX_TICKET_SEQ),
                Ok(k) => {
                    let s = old(self).next_seq_spec(t);
                    &&& (t as usize) < old(self).count_spec()
                    &&& k == (Ticket { timeline: t, seq: s })
                    &&& k != Ticket::NONE
                    &&& final(self).valid_ticket(k)
                    &&& final(self).event_at_spec(t, s) == event
                    &&& final(self).next_seq_spec(t) == s + 1
                    &&& final(self).confirmed_seq_spec(t) == old(self).confirmed_seq_spec(t)
                    &&& final(ledger).submitted.map() == old(ledger).submitted.map().insert(
                        event,
                        receipt.value(),
                    )
                    &&& final(ledger).knows == old(ledger).knows
                    &&& final(ledger).succeeded == old(ledger).succeeded
                    &&& final(ledger).revoked == old(ledger).revoked
                },
            },
    {
        let idx = t as usize;
        if idx >= self.kinds.len() {
            proof {
                old(ledger).lemma_extends_refl();
            }
            return Err(MonitorError::InvalidTimeline);
        }
        let s = self.next_seq[idx];
        if s > MAX_TICKET_SEQ {
            proof {
                old(ledger).lemma_extends_refl();
            }
            return Err(MonitorError::SequenceExhausted);
        }
        proof {
            ledger.record_submitted(receipt);
            self.events = Ghost(self.events@.insert((t, s), event));
        }
        self.next_seq.set(idx, s + 1);
        proof {
            broadcast use
                vstd::map::group_map_lemmas,
                vstd::imap::group_imap_lemmas,
                vstd::iset::group_iset_lemmas,
            ;

            assert forall|u: u16, q: u64|
                self.issued(u, q) implies #[trigger] self.events@.contains_key((u, q))
                && ledger.submitted.dom().contains(self.events@[(u, q)]) by {
                if (u, q) != (t, s) {
                    assert(old(self).issued(u, q));
                }
            }
            assert forall|u: u16, q: u64|
                (u as usize) < self.kinds@.len() && 1 <= q
                    <= self.confirmed_seq@[u as int] implies #[trigger] self.observed(
                u,
                q,
                node,
                ledger.knows,
            ) by {
                assert(old(self).observed(u, q, node, old(ledger).knows));
            }
            assert forall|u: u16, i: int|
                (u as usize) < self.kinds@.len() && #[trigger] self.windows@[u as int].bit_set(
                    i,
                ) implies {
                let q = (self.confirmed_seq@[u as int] + 1 + i) as u64;
                self.issued(u, q) && self.observed(u, q, node, ledger.knows)
            } by {
                let q = (old(self).confirmed_seq@[u as int] + 1 + i) as u64;
                assert(old(self).issued(u, q));
                assert(old(self).observed(u, q, node, old(ledger).knows));
            }
        }
        Ok(Ticket { timeline: t, seq: s })
    }

    pub fn advance_confirmed(
        &mut self,
        t: u16,
        new_confirmed: u64,
        Tracked(knows): Tracked<Knows>,
        Tracked(ledger): Tracked<&mut KnowledgeLedger>,
        Ghost(node): Ghost<NodeId>,
    ) -> (r: Result<(), MonitorError>)
        requires
            old(self).well_formed(knows.instance_id(), node, old(ledger)),
            forall|s: u64|
                (t as usize) < old(self).count_spec() && old(self).confirmed_seq_spec(t) < s
                    <= new_confirmed && s < old(self).next_seq_spec(t) ==> #[trigger] old(
                    self,
                ).observed(t, s, node, knows) || old(self).observed(t, s, node, old(ledger).knows),
        ensures
            final(self).well_formed(knows.instance_id(), node, final(ledger)),
            final(self).count_spec() == old(self).count_spec(),
            timelines_monotone(old(self), final(self)),
            final(ledger).extends(*old(ledger)),
            final(ledger).submitted == old(ledger).submitted,
            final(ledger).succeeded == old(ledger).succeeded,
            final(ledger).revoked == old(ledger).revoked,
            match r {
                Err(_) => *final(self) == *old(self) && *final(ledger) == *old(ledger),
                Ok(()) => (t as usize) < old(self).count_spec() && final(self).confirmed_seq_spec(t)
                    == new_confirmed && new_confirmed >= old(self).confirmed_seq_spec(t)
                    && new_confirmed < old(self).next_seq_spec(t),
            },
    {
        let idx = t as usize;
        if idx >= self.kinds.len() {
            proof {
                old(ledger).lemma_extends_refl();
            }
            return Err(MonitorError::InvalidTimeline);
        }
        let cur = self.confirmed_seq[idx];
        if new_confirmed < cur || new_confirmed >= self.next_seq[idx] {
            proof {
                old(ledger).lemma_extends_refl();
            }
            return Err(MonitorError::InvalidArgument);
        }
        let delta = new_confirmed - cur;
        let mut w = self.windows[idx];
        if delta > 0 {
            w = CompletionWindow::new();
        }
        self.confirmed_seq.set(idx, new_confirmed);
        self.windows.set(idx, w);
        proof {
            broadcast use vstd::iset::group_iset_lemmas;

            ledger.record_knows(knows);
            assert forall|u: u16, s: u64|
                self.issued(u, s) implies #[trigger] self.events@.contains_key((u, s))
                && ledger.submitted.dom().contains(self.events@[(u, s)]) by {
                assert(old(self).issued(u, s));
            }
            assert forall|u: u16, s: u64|
                (u as usize) < self.kinds@.len() && 1 <= s
                    <= self.confirmed_seq@[u as int] implies #[trigger] self.observed(
                u,
                s,
                node,
                ledger.knows,
            ) by {
                if u != t || s <= cur {
                    assert(old(self).observed(u, s, node, old(ledger).knows));
                } else {
                    assert(old(self).observed(t, s, node, knows) || old(self).observed(
                        t,
                        s,
                        node,
                        old(ledger).knows,
                    ));
                }
            }
            assert forall|u: u16, i: int|
                (u as usize) < self.kinds@.len() && #[trigger] self.windows@[u as int].bit_set(
                    i,
                ) implies {
                let s = (self.confirmed_seq@[u as int] + 1 + i) as u64;
                self.issued(u, s) && self.observed(u, s, node, ledger.knows)
            } by {
                assert(u != t || delta == 0);
                let s = (old(self).confirmed_seq@[u as int] + 1 + i) as u64;
                assert(old(self).windows@[u as int].bit_set(i));
                assert(old(self).observed(u, s, node, old(ledger).knows));
            }
        }
        Ok(())
    }

    /// Out-of-order completion via the timeline's 64-bit completion bitmap.
    pub fn complete_seq(
        &mut self,
        t: u16,
        completed_seq: u64,
        Tracked(knows): Tracked<Knows>,
        Tracked(ledger): Tracked<&mut KnowledgeLedger>,
        Ghost(node): Ghost<NodeId>,
    ) -> (r: Result<u64, MonitorError>)
        requires
            old(self).well_formed(knows.instance_id(), node, old(ledger)),
            old(self).issued(t, completed_seq) ==> old(self).observed(
                t,
                completed_seq,
                node,
                knows,
            ),
        ensures
            final(self).well_formed(knows.instance_id(), node, final(ledger)),
            final(self).count_spec() == old(self).count_spec(),
            timelines_monotone(old(self), final(self)),
            final(ledger).extends(*old(ledger)),
            final(ledger).submitted == old(ledger).submitted,
            final(ledger).succeeded == old(ledger).succeeded,
            final(ledger).revoked == old(ledger).revoked,
            match r {
                Err(_) => *final(self) == *old(self) && *final(ledger) == *old(ledger),
                Ok(adv) => (t as usize) < old(self).count_spec() && final(self).confirmed_seq_spec(
                    t,
                ) == old(self).confirmed_seq_spec(t) + adv && final(ledger).knows.set() == old(
                    ledger,
                ).knows.set().union(knows.set()),
            },
    {
        let idx = t as usize;
        if idx >= self.kinds.len() {
            proof {
                old(ledger).lemma_extends_refl();
            }
            return Err(MonitorError::InvalidTimeline);
        }
        let next = self.next_seq[idx];
        if completed_seq == 0 || completed_seq >= next {
            proof {
                old(ledger).lemma_extends_refl();
            }
            return Err(MonitorError::InvalidTicket);
        }
        let cur = self.confirmed_seq[idx];
        if completed_seq <= cur {
            proof {
                ledger.record_knows(knows);
                self.lemma_well_formed_ledger_extends(
                    knows.instance_id(),
                    node,
                    old(ledger),
                    ledger,
                );
            }
            return Ok(0);
        }
        if completed_seq - cur > WINDOW_CAPACITY {
            proof {
                old(ledger).lemma_extends_refl();
            }
            return Err(MonitorError::CapacityExhausted);
        }
        let mut w = self.windows[idx];
        let mut new_confirmed = cur;
        let adv = w.mark_and_advance(&mut new_confirmed, completed_seq);
        self.windows.set(idx, w);
        self.confirmed_seq.set(idx, new_confirmed);
        proof {
            self.lemma_complete_seq_post(
                old(self),
                t,
                cur,
                completed_seq,
                adv,
                knows,
                ledger,
                node,
            );
        }
        Ok(adv)
    }

    proof fn lemma_complete_seq_confirmed_obs(
        &self,
        before: &Self,
        t: u16,
        cur: u64,
        completed_seq: u64,
        adv: u64,
        id: InstanceId,
        node: NodeId,
        knows: Knows,
        l_before: &KnowledgeLedger,
        l_after: &KnowledgeLedger,
    )
        requires
            before.well_formed(id, node, l_before),
            (t as usize) < before.kinds@.len(),
            cur == before.confirmed_seq@[t as int],
            cur < completed_seq < before.next_seq@[t as int],
            before.observed(t, completed_seq, node, knows),
            self.kinds@ == before.kinds@,
            self.events == before.events,
            self.confirmed_seq@ == before.confirmed_seq@.update(t as int, (cur + adv) as u64),
            l_after.knows.set() == l_before.knows.set().union(knows.set()),
            forall|i: int|
                0 <= i < adv ==> #[trigger] before.windows@[t as int].bit_set(i) || cur + 1 + i
                    == completed_seq,
        ensures
            forall|u: u16, s: u64|
                (u as usize) < self.kinds@.len() && 1 <= s <= self.confirmed_seq@[u as int]
                    ==> #[trigger] self.observed(u, s, node, l_after.knows),
    {
        broadcast use vstd::iset::group_iset_lemmas;

        assert forall|u: u16, s: u64|
            (u as usize) < self.kinds@.len() && 1 <= s
                <= self.confirmed_seq@[u as int] implies #[trigger] self.observed(
            u,
            s,
            node,
            l_after.knows,
        ) by {
            if u != t || s <= cur {
                assert(before.observed(u, s, node, l_before.knows));
            } else if s != completed_seq {
                let off = (s - cur - 1) as int;
                assert(before.windows@[t as int].bit_set(off));
                assert(before.observed(t, s, node, l_before.knows));
            }
        }
    }

    proof fn lemma_complete_seq_window_obs(
        &self,
        before: &Self,
        t: u16,
        cur: u64,
        completed_seq: u64,
        adv: u64,
        id: InstanceId,
        node: NodeId,
        knows: Knows,
        l_before: &KnowledgeLedger,
        l_after: &KnowledgeLedger,
    )
        requires
            before.well_formed(id, node, l_before),
            (t as usize) < before.kinds@.len(),
            cur == before.confirmed_seq@[t as int],
            cur < completed_seq < before.next_seq@[t as int],
            completed_seq - cur <= WINDOW_CAPACITY,
            adv <= WINDOW_CAPACITY,
            cur + adv < before.next_seq@[t as int],
            before.observed(t, completed_seq, node, knows),
            self.kinds@ == before.kinds@,
            self.next_seq@ == before.next_seq@,
            self.events == before.events,
            self.confirmed_seq@ == before.confirmed_seq@.update(t as int, (cur + adv) as u64),
            self.windows@.len() == before.windows@.len(),
            forall|u: int|
                0 <= u < self.windows@.len() && u != t as int ==> self.windows@[u]
                    == before.windows@[u],
            l_after.knows.set() == l_before.knows.set().union(knows.set()),
            forall|i: int|
                0 <= i ==> #[trigger] self.windows@[t as int].bit_set(i) == (
                before.windows@[t as int].bit_set(i + adv) || cur + adv + 1 + i == completed_seq),
        ensures
            forall|u: u16, i: int|
                (u as usize) < self.kinds@.len() && #[trigger] self.windows@[u as int].bit_set(i)
                    ==> {
                    let s = (self.confirmed_seq@[u as int] + 1 + i) as u64;
                    self.issued(u, s) && self.observed(u, s, node, l_after.knows)
                },
    {
        assert forall|u: u16, i: int|
            (u as usize) < self.kinds@.len() && #[trigger] self.windows@[u as int].bit_set(
                i,
            ) implies {
            let s = (self.confirmed_seq@[u as int] + 1 + i) as u64;
            self.issued(u, s) && self.observed(u, s, node, l_after.knows)
        } by {
            self.windows@[u as int].lemma_bit_set_bounds(i);
            let s = (self.confirmed_seq@[u as int] + 1 + i) as u64;
            if u != t {
                assert(before.windows@[u as int].bit_set(i));
                assert(before.observed(u, s, node, l_before.knows));
                assert(l_after.knows.set().contains((node, self.event_at_spec(u, s))));
            } else {
                assert(self.confirmed_seq@[t as int] == cur + adv);
                assert(cur + adv <= MAX_TICKET_SEQ);
                assert(s as int == cur + adv + 1 + i);
                if s == completed_seq {
                    assert(self.issued(t, completed_seq));
                    assert(l_after.knows.set().contains(
                        (node, self.event_at_spec(t, completed_seq)),
                    ));
                } else {
                    assert(before.windows@[t as int].bit_set(i + adv));
                    assert((before.confirmed_seq@[t as int] + 1 + (i + adv)) as u64 == s);
                    assert(before.issued(t, s));
                    assert(before.observed(t, s, node, l_before.knows));
                    assert(l_after.knows.set().contains((node, self.event_at_spec(t, s))));
                }
            }
        }
    }

    proof fn lemma_complete_seq_post(
        &self,
        before: &Self,
        t: u16,
        cur: u64,
        completed_seq: u64,
        adv: u64,
        tracked knows: Knows,
        tracked ledger: &mut KnowledgeLedger,
        node: NodeId,
    )
        requires
            before.well_formed(knows.instance_id(), node, old(ledger)),
            (t as usize) < before.kinds@.len(),
            cur == before.confirmed_seq@[t as int],
            cur < completed_seq < before.next_seq@[t as int],
            completed_seq - cur <= WINDOW_CAPACITY,
            before.observed(t, completed_seq, node, knows),
            self.kinds@ == before.kinds@,
            self.next_seq@ == before.next_seq@,
            self.events == before.events,
            self.confirmed_seq@ == before.confirmed_seq@.update(t as int, (cur + adv) as u64),
            self.windows@.len() == before.windows@.len(),
            forall|u: int|
                0 <= u < self.windows@.len() && u != t as int ==> self.windows@[u]
                    == before.windows@[u],
            self.windows@[t as int].well_formed(),
            adv <= WINDOW_CAPACITY,
            forall|i: int|
                0 <= i < adv ==> #[trigger] before.windows@[t as int].bit_set(i) || cur + 1 + i
                    == completed_seq,
            forall|i: int|
                0 <= i ==> #[trigger] self.windows@[t as int].bit_set(i) == (
                before.windows@[t as int].bit_set(i + adv) || cur + adv + 1 + i == completed_seq),
        ensures
            self.well_formed(knows.instance_id(), node, final(ledger)),
            self.count_spec() == before.count_spec(),
            timelines_monotone(before, self),
            final(ledger).extends(*old(ledger)),
            final(ledger).knows.set() == old(ledger).knows.set().union(knows.set()),
            final(ledger).submitted == old(ledger).submitted,
            final(ledger).succeeded == old(ledger).succeeded,
            final(ledger).revoked == old(ledger).revoked,
    {
        let id = knows.instance_id();
        let ghost l0 = *ledger;
        let ghost k0 = knows;
        ledger.record_knows(knows);
        if adv > 0 {
            let last_i = (adv - 1) as int;
            assert(before.windows@[t as int].bit_set(last_i) || cur + 1 + last_i == completed_seq);
            if cur + 1 + last_i != completed_seq {
                assert(before.issued(t, (cur + adv) as u64));
            }
            assert(cur + adv < before.next_seq@[t as int]);
        }
        assert forall|u: u16, s: u64|
            self.issued(u, s) implies #[trigger] self.events@.contains_key((u, s))
            && ledger.submitted.dom().contains(self.events@[(u, s)]) by {
            assert(before.issued(u, s));
        }
        self.lemma_complete_seq_confirmed_obs(
            before,
            t,
            cur,
            completed_seq,
            adv,
            id,
            node,
            k0,
            &l0,
            ledger,
        );
        self.lemma_complete_seq_window_obs(
            before,
            t,
            cur,
            completed_seq,
            adv,
            id,
            node,
            k0,
            &l0,
            ledger,
        );
    }
}

pub open spec fn timelines_monotone(before: &TimelineTable, after: &TimelineTable) -> bool {
    &&& before.count_spec() <= after.count_spec()
    &&& forall|t: u16|
        (t as usize) < before.count_spec() ==> #[trigger] before.kind_spec(t) == after.kind_spec(t)
    &&& forall|t: u16|
        (t as usize) < before.count_spec() ==> #[trigger] before.next_seq_spec(t)
            <= after.next_seq_spec(t)
    &&& forall|t: u16|
        (t as usize) < before.count_spec() ==> #[trigger] before.confirmed_seq_spec(t)
            <= after.confirmed_seq_spec(t)
    &&& forall|t: u16, s: u64|
        before.issued(t, s) ==> #[trigger] after.event_at_spec(t, s) == before.event_at_spec(t, s)
}

pub proof fn lemma_timelines_monotone_refl(t: &TimelineTable)
    ensures
        timelines_monotone(t, t),
{
}

pub proof fn lemma_timelines_monotone_trans(a: &TimelineTable, b: &TimelineTable, c: &TimelineTable)
    requires
        timelines_monotone(a, b),
        timelines_monotone(b, c),
    ensures
        timelines_monotone(a, c),
{
    assert forall|t: u16, s: u64| a.issued(t, s) implies #[trigger] c.event_at_spec(t, s)
        == a.event_at_spec(t, s) by {
        assert(b.issued(t, s));
    }
}

pub proof fn lemma_monotone_preserves_ticket(
    before: &TimelineTable,
    after: &TimelineTable,
    k: Ticket,
)
    requires
        timelines_monotone(before, after),
    ensures
        before.valid_ticket(k) ==> after.valid_ticket(k),
        before.retired(k) ==> after.retired(k),
{
}

pub proof fn lemma_monotone_preserves_ticket_covers(
    before: &TimelineTable,
    after: &TimelineTable,
    k: Ticket,
    e: TransferEvent,
)
    requires
        timelines_monotone(before, after),
        before.valid_ticket(k),
        before.ticket_covers(k, e),
    ensures
        after.ticket_covers(k, e),
{
    let s = choose|s: u64| 1 <= s <= k.seq && #[trigger] before.event_at_spec(k.timeline, s) == e;
    assert(before.issued(k.timeline, s));
    assert(after.event_at_spec(k.timeline, s) == e);
}

// ---------------------------------------------------------------------------
// EventFenceTable (Generation-Refcounted Event Fence Slots)
// ---------------------------------------------------------------------------
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FenceId {
    pub index: u32,
    pub generation: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FenceSlot {
    pub generation: u32,
    pub allocated: bool,
    pub ticket: Ticket,
    pub retired: bool,
    pub active_refs: u32,
}

pub struct EventFenceTable {
    slots: Vec<FenceSlot>,
}

impl EventFenceTable {
    pub open spec fn can_recycle(slot: FenceSlot) -> bool {
        !slot.allocated || (slot.retired && slot.active_refs == 0 && slot.generation < u32::MAX)
    }

    pub closed spec fn len_spec(&self) -> nat {
        self.slots@.len()
    }

    pub closed spec fn slot_spec(&self, idx: int) -> FenceSlot {
        self.slots@[idx]
    }

    pub open spec fn valid_fence_id(&self, id: FenceId) -> bool {
        (id.index as usize) < self.len_spec() && {
            let s = self.slot_spec(id.index as int);
            s.allocated && s.generation == id.generation
        }
    }

    pub closed spec fn well_formed(&self, timelines: &TimelineTable) -> bool {
        &&& self.slots@.len() <= MAX_FENCES
        &&& forall|i: int|
            0 <= i < self.slots@.len() ==> {
                let s = #[trigger] self.slots@[i];
                &&& s.generation >= 1
                &&& s.allocated ==> timelines.valid_ticket(s.ticket)
                &&& (s.allocated && s.retired) ==> timelines.retired(s.ticket)
            }
    }

    /// A live fence slot cannot be recycled until it is both retired and unreferenced.
    pub proof fn lemma_cannot_recycle_live_fence(slot: FenceSlot)
        requires
            slot.allocated,
            !slot.retired || slot.active_refs > 0,
        ensures
            !Self::can_recycle(slot),
    {
    }

    pub proof fn lemma_preserve_timelines_monotone(
        &self,
        before: &TimelineTable,
        after: &TimelineTable,
    )
        requires
            self.well_formed(before),
            timelines_monotone(before, after),
        ensures
            self.well_formed(after),
    {
        assert forall|i: int| 0 <= i < self.slots@.len() implies {
            let s = #[trigger] self.slots@[i];
            &&& s.generation >= 1
            &&& s.allocated ==> after.valid_ticket(s.ticket)
            &&& (s.allocated && s.retired) ==> after.retired(s.ticket)
        } by {
            let s = self.slots@[i];
            if s.allocated {
                lemma_monotone_preserves_ticket(before, after, s.ticket);
            }
        }
    }

    pub fn new() -> (r: Self)
        ensures
            r.len_spec() == 0,
            forall|t: &TimelineTable| #[trigger] r.well_formed(t),
    {
        Self { slots: Vec::new() }
    }

    pub fn allocate_fence(&mut self, ticket: Ticket, timelines: &TimelineTable) -> (r: Result<
        FenceId,
        MonitorError,
    >)
        requires
            timelines.bounds_ok(),
            old(self).well_formed(timelines),
        ensures
            final(self).well_formed(timelines),
            match r {
                Err(_) => *final(self) == *old(self),
                Ok(fid) => {
                    &&& final(self).valid_fence_id(fid)
                    &&& final(self).slot_spec(fid.index as int).ticket == ticket
                    &&& final(self).slot_spec(fid.index as int).active_refs == 1
                    &&& !final(self).slot_spec(fid.index as int).retired
                    &&& ((fid.index as usize) < old(self).len_spec() ==> {
                        let prev = old(self).slot_spec(fid.index as int);
                        Self::can_recycle(prev) && (!prev.allocated || (prev.retired
                            && prev.active_refs == 0 && fid.generation == prev.generation + 1))
                    })
                },
            },
    {
        if !timelines.contains_ticket(ticket) {
            return Err(MonitorError::InvalidTicket);
        }
        let len = self.slots.len();
        let mut i: usize = 0;
        while i < len
            invariant
                i <= len,
                len == self.slots@.len(),
                timelines.valid_ticket(ticket),
                self.well_formed(timelines),
                *self == *old(self),
            decreases len - i,
        {
            let cur = self.slots[i];
            if !cur.allocated || (cur.retired && cur.active_refs == 0 && cur.generation
                < u32::MAX) {
                assert(old(self).slots@[i as int].generation >= 1);
                let next_gen = if cur.allocated {
                    cur.generation + 1
                } else {
                    cur.generation
                };
                let fresh = FenceSlot {
                    generation: next_gen,
                    allocated: true,
                    ticket,
                    retired: false,
                    active_refs: 1,
                };
                self.slots.set(i, fresh);
                assert(timelines.valid_ticket(ticket));
                assert forall|j: int| 0 <= j < self.slots@.len() implies {
                    let s = #[trigger] self.slots@[j];
                    &&& s.generation >= 1
                    &&& s.allocated ==> timelines.valid_ticket(s.ticket)
                    &&& (s.allocated && s.retired) ==> timelines.retired(s.ticket)
                } by {
                    if j == i as int {
                        assert(self.slots@[j] == fresh);
                    } else {
                        let prev = old(self).slots@[j];
                        assert(self.slots@[j] == prev);
                    }
                }
                return Ok(FenceId { index: i as u32, generation: next_gen });
            }
            i += 1;
        }
        if len >= MAX_FENCES {
            return Err(MonitorError::CapacityExhausted);
        }
        let fresh = FenceSlot {
            generation: 1,
            allocated: true,
            ticket,
            retired: false,
            active_refs: 1,
        };
        self.slots.push(fresh);
        Ok(FenceId { index: len as u32, generation: 1 })
    }

    /// Validates a fence ID, failing closed (`Err(InvalidFence)`) on generation mismatch.
    pub fn validate_fence(&self, id: FenceId) -> (r: Result<Ticket, MonitorError>)
        ensures
            match r {
                Ok(k) => self.valid_fence_id(id) && k == self.slot_spec(id.index as int).ticket,
                Err(e) => e == MonitorError::InvalidFence && !self.valid_fence_id(id),
            },
    {
        let idx = id.index as usize;
        if idx >= self.slots.len() {
            return Err(MonitorError::InvalidFence);
        }
        let slot = self.slots[idx];
        if !slot.allocated || slot.generation != id.generation {
            return Err(MonitorError::InvalidFence);
        }
        Ok(slot.ticket)
    }

    /// Inspect a validated fence slot's metadata (returns `None` if stale or unallocated).
    pub fn fence_slot(&self, id: FenceId) -> (r: Option<FenceSlot>)
        ensures
            match r {
                Some(s) => self.valid_fence_id(id) && s == self.slot_spec(id.index as int),
                None => !self.valid_fence_id(id),
            },
    {
        let idx = id.index as usize;
        if idx >= self.slots.len() {
            return None;
        }
        let slot = self.slots[idx];
        if !slot.allocated || slot.generation != id.generation {
            return None;
        }
        Some(slot)
    }

    pub fn retain_fence(&mut self, id: FenceId, Ghost(timelines): Ghost<&TimelineTable>) -> (r:
        Result<(), MonitorError>)
        requires
            old(self).well_formed(timelines),
        ensures
            final(self).well_formed(timelines),
            match r {
                Err(_) => *final(self) == *old(self),
                Ok(()) => old(self).valid_fence_id(id) && final(self).valid_fence_id(id)
                    && final(self).slot_spec(id.index as int).active_refs == old(self).slot_spec(
                    id.index as int,
                ).active_refs + 1,
            },
    {
        let idx = id.index as usize;
        if idx >= self.slots.len() {
            return Err(MonitorError::InvalidFence);
        }
        let mut slot = self.slots[idx];
        if !slot.allocated || slot.generation != id.generation || slot.retired {
            return Err(MonitorError::InvalidFence);
        }
        if slot.active_refs == u32::MAX {
            return Err(MonitorError::CapacityExhausted);
        }
        slot.active_refs = slot.active_refs + 1;
        self.slots.set(idx, slot);
        Ok(())
    }

    pub fn release_fence(&mut self, id: FenceId, Ghost(timelines): Ghost<&TimelineTable>) -> (r:
        Result<(), MonitorError>)
        requires
            old(self).well_formed(timelines),
        ensures
            final(self).well_formed(timelines),
            match r {
                Err(_) => *final(self) == *old(self),
                Ok(()) => old(self).valid_fence_id(id) && old(self).slot_spec(
                    id.index as int,
                ).active_refs > 0 && final(self).slot_spec(id.index as int).active_refs == old(
                    self,
                ).slot_spec(id.index as int).active_refs - 1,
            },
    {
        let idx = id.index as usize;
        if idx >= self.slots.len() {
            return Err(MonitorError::InvalidFence);
        }
        let mut slot = self.slots[idx];
        if !slot.allocated || slot.generation != id.generation || slot.active_refs == 0 {
            return Err(MonitorError::InvalidFence);
        }
        slot.active_refs = slot.active_refs - 1;
        self.slots.set(idx, slot);
        Ok(())
    }

    pub fn retire_fence(&mut self, id: FenceId, timelines: &TimelineTable) -> (r: Result<
        (),
        MonitorError,
    >)
        requires
            timelines.bounds_ok(),
            old(self).well_formed(timelines),
        ensures
            final(self).well_formed(timelines),
            match r {
                Err(_) => *final(self) == *old(self),
                Ok(()) => old(self).valid_fence_id(id) && final(self).slot_spec(
                    id.index as int,
                ).retired && timelines.retired(final(self).slot_spec(id.index as int).ticket),
            },
    {
        let idx = id.index as usize;
        if idx >= self.slots.len() {
            return Err(MonitorError::InvalidFence);
        }
        let mut slot = self.slots[idx];
        if !slot.allocated || slot.generation != id.generation {
            return Err(MonitorError::InvalidFence);
        }
        if !timelines.is_retired(slot.ticket) {
            return Err(MonitorError::WouldConflict);
        }
        slot.retired = true;
        self.slots.set(idx, slot);
        Ok(())
    }
}

} // verus!
