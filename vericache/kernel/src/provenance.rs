//! Knowledge ledger, write-once version ledger, slot/share tokens, and
//! inductive value certificates (`DirectWrite`, `CopyHop`, `SliceCopyHop`,
//! `RemoteReadHop`, `AssembledShards`, `ReadOnlySlab`).
use crate::types::{SlabId, VersionId};
#[cfg(verus_only)]
use vericache_tokens::history::{
    reachable, reachable_is_well_formed, reachable_satisfies_invariant, read_fenced_before, History,
};
#[cfg(verus_only)]
use vericache_tokens::order::is_last;
#[cfg(verus_only)]
use vericache_tokens::space::{conflict_at, restrict, Effect, Snapshot};
use vericache_tokens::storage_domain::*;
use vericache_tokens::tracked::{Frontier, HistoryTokens, Slot};
#[cfg(verus_only)]
use vericache_tokens::value::{
    every_event_isolated, lemma_guarded_read_observes_writer, read_returns_last_write, valid_run,
    value_at_start, writers_before, Run,
};
#[cfg(verus_only)]
use vericache_tokens::write_once::{binding_agree, binding_duplicate};
use vericache_tokens::write_once::{WriteOnceTokens, WriteOnceTransitions};
use vstd::prelude::*;
use vstd::tokens::InstanceId;
#[cfg(verus_only)]
use vstd::tokens::{ElementToken, IMapToken, ISetToken, KeyValueToken};

verus! {

pub type Submitted = HistoryTokens::submitted<TransferDomain>;

pub type SubmittedMap = HistoryTokens::submitted_map<TransferDomain>;

pub type Knows = HistoryTokens::knows_set<TransferDomain>;

pub type RevokedToken = HistoryTokens::revoked<TransferDomain>;

pub type RevokedMap = HistoryTokens::revoked_map<TransferDomain>;

pub type RegionMap = HistoryTokens::region_map<TransferDomain>;

pub type ReadShareMap = HistoryTokens::read_share_map<TransferDomain>;

pub type UnusedEvent = HistoryTokens::unused<TransferDomain>;

pub type UnusedEventSet = HistoryTokens::unused_set<TransferDomain>;

pub type UnusedShare = HistoryTokens::unused_shares<TransferDomain>;

pub type UnusedShareSet = HistoryTokens::unused_shares_set<TransferDomain>;

pub type VersionKey = (NodeId, u64);

pub type VersionBinding = WriteOnceTokens::bindings<VersionKey, Seq<u8>>;

#[cfg(verus_only)]
pub type TransferHistory = History<TransferDomain>;

#[cfg(verus_only)]
pub type TransferRun = Run<TransferDomain>;

// ---------------------------------------------------------------------------
// Tracked tokens: Succeeded, SlotToken, ShareLease, FenceRight
// ---------------------------------------------------------------------------
/// Proof witness that a fallible completion (`IoUring`, `RdmaQp`) succeeded.
#[cfg_attr(not(verus_only), allow(dead_code))]
pub tracked struct Succeeded {
    ghost instance: InstanceId,
    ghost event: TransferEvent,
}

impl Succeeded {
    pub closed spec fn instance_id(self) -> InstanceId {
        self.instance
    }

    pub closed spec fn event(self) -> TransferEvent {
        self.event
    }

    pub proof fn mint(instance: InstanceId, event: TransferEvent) -> (tracked r: Self)
        ensures
            r.instance_id() == instance,
            r.event() == event,
    {
        Self { instance, event }
    }

    pub proof fn duplicate(tracked &self) -> (tracked copy: Self)
        ensures
            copy == *self,
    {
        Self { instance: self.instance, event: self.event }
    }
}

pub tracked struct SucceededMap {
    pub ghost instance_id: InstanceId,
    pub tracked witnesses: Map<TransferEvent, Succeeded>,
}

impl SucceededMap {
    pub open spec fn dom(self) -> Set<TransferEvent> {
        self.witnesses.dom()
    }

    pub open spec fn contains(self, event: TransferEvent) -> bool {
        self.witnesses.contains_key(event)
    }

    pub open spec fn well_formed(self) -> bool {
        forall|e: TransferEvent|
            self.contains(e) ==> #[trigger] self.witnesses[e].event() == e
                && self.witnesses[e].instance_id() == self.instance_id
    }

    pub proof fn empty(id: InstanceId) -> (tracked r: Self)
        ensures
            r.instance_id == id,
            r.well_formed(),
            r.witnesses == Map::<TransferEvent, Succeeded>::empty(),
    {
        Self { instance_id: id, witnesses: Map::tracked_empty() }
    }

    pub proof fn insert(tracked &mut self, tracked witness: Succeeded)
        requires
            old(self).well_formed(),
            witness.instance_id() == old(self).instance_id,
        ensures
            final(self).well_formed(),
            final(self).instance_id == old(self).instance_id,
            final(self).witnesses == old(self).witnesses.insert(witness.event(), witness),
    {
        broadcast use vstd::map::group_map_lemmas;

        self.witnesses.tracked_insert(witness.event(), witness);
    }
}

/// Exclusive single-slot region token wrapping a singleton `RegionMap`.
#[cfg_attr(not(verus_only), allow(dead_code))]
pub tracked struct SlotToken {
    ghost loc: SlotLoc,
    tracked map: RegionMap,
}

impl SlotToken {
    pub closed spec fn well_formed(self) -> bool {
        self.map.dom() == ISet::empty().insert(self.loc)
    }

    pub closed spec fn instance_id(self) -> InstanceId {
        self.map.instance_id()
    }

    pub closed spec fn loc(self) -> SlotLoc {
        self.loc
    }

    pub closed spec fn value(self) -> Slot<TransferDomain> {
        self.map.map()[self.loc]
    }

    pub proof fn from_raw(tracked kv: HistoryTokens::region<TransferDomain>) -> (tracked tok: Self)
        ensures
            tok.well_formed(),
            tok.instance_id() == kv.instance_id(),
            tok.loc() == kv.key(),
            tok.value() == kv.value(),
    {
        broadcast use vstd::imap::group_imap_lemmas, vstd::iset::group_iset_lemmas;

        let loc = kv.key();
        let tracked mut m = RegionMap::empty(kv.instance_id());
        m.insert(kv);
        assert(m.dom() =~= ISet::empty().insert(loc));
        Self { loc, map: m }
    }

    pub proof fn from_singleton_map(loc: SlotLoc, tracked map: RegionMap) -> (tracked tok: Self)
        requires
            map.dom() == ISet::empty().insert(loc),
        ensures
            tok.well_formed(),
            tok.instance_id() == map.instance_id(),
            tok.loc() == loc,
            tok.value() == map.map()[loc],
    {
        Self { loc, map }
    }

    pub proof fn into_singleton_map(tracked self) -> (tracked map: RegionMap)
        requires
            self.well_formed(),
        ensures
            map.instance_id() == self.instance_id(),
            map.dom() == ISet::empty().insert(self.loc()),
            map.map()[self.loc()] == self.value(),
    {
        self.map
    }
}

pub open spec fn slot_owned(
    tok: SlotToken,
    id: InstanceId,
    loc: SlotLoc,
    fr: Frontier<TransferDomain>,
) -> bool {
    tok.well_formed() && tok.instance_id() == id && tok.loc() == loc && tok.value() == Slot::Owned(
        fr,
    )
}

pub open spec fn slot_lent(
    tok: SlotToken,
    id: InstanceId,
    loc: SlotLoc,
    base: Frontier<TransferDomain>,
    shares: ISet<TransferShare>,
) -> bool {
    tok.well_formed() && tok.instance_id() == id && tok.loc() == loc && tok.value() == (Slot::Lent {
        base,
        shares,
    })
}

/// Exclusive single-share read lease token wrapping a singleton `ReadShareMap`.
#[cfg_attr(not(verus_only), allow(dead_code))]
pub tracked struct ShareLease {
    ghost loc: SlotLoc,
    ghost share: TransferShare,
    tracked map: ReadShareMap,
}

impl ShareLease {
    pub closed spec fn well_formed(self) -> bool {
        self.map.dom() == ISet::empty().insert((self.loc, self.share))
    }

    pub closed spec fn instance_id(self) -> InstanceId {
        self.map.instance_id()
    }

    pub closed spec fn loc(self) -> SlotLoc {
        self.loc
    }

    pub closed spec fn share(self) -> TransferShare {
        self.share
    }

    pub closed spec fn frontier(self) -> Frontier<TransferDomain> {
        self.map.map()[(self.loc, self.share)]
    }

    pub proof fn from_singleton_map(
        loc: SlotLoc,
        share: TransferShare,
        tracked map: ReadShareMap,
    ) -> (tracked lease: Self)
        requires
            map.dom() == ISet::empty().insert((loc, share)),
        ensures
            lease.well_formed(),
            lease.instance_id() == map.instance_id(),
            lease.loc() == loc,
            lease.share() == share,
            lease.frontier() == map.map()[(loc, share)],
    {
        Self { loc, share, map }
    }

    pub proof fn into_singleton_map(tracked self) -> (tracked map: ReadShareMap)
        requires
            self.well_formed(),
        ensures
            map.instance_id() == self.instance_id(),
            map.dom() == ISet::empty().insert((self.loc(), self.share())),
            map.map()[(self.loc(), self.share())] == self.frontier(),
    {
        self.map
    }
}

/// Linear right authorizing unilateral fenced revocation of one RDMA share.
#[cfg_attr(not(verus_only), allow(dead_code))]
pub tracked struct FenceRight {
    ghost instance: InstanceId,
    ghost loc: SlotLoc,
    ghost share: TransferShare,
}

impl FenceRight {
    pub closed spec fn instance_id(self) -> InstanceId {
        self.instance
    }

    pub closed spec fn loc(self) -> SlotLoc {
        self.loc
    }

    pub closed spec fn share(self) -> TransferShare {
        self.share
    }

    pub(crate) proof fn mint(
        instance: InstanceId,
        loc: SlotLoc,
        share: TransferShare,
    ) -> (tracked r: Self)
        ensures
            r.instance_id() == instance,
            r.loc() == loc,
            r.share() == share,
    {
        Self { instance, loc, share }
    }
}

// ---------------------------------------------------------------------------
// KnowledgeLedger
// ---------------------------------------------------------------------------
pub tracked struct KnowledgeLedger {
    pub tracked submitted: SubmittedMap,
    pub tracked knows: Knows,
    pub tracked succeeded: SucceededMap,
    pub tracked revoked: RevokedMap,
}

pub open spec fn revoked_submap(a: RevokedMap, b: RevokedMap) -> bool {
    forall|k: (SlotLoc, TransferShare)| #[trigger]
        a.dom().contains(k) ==> b.dom().contains(k) && b.map()[k] == a.map()[k]
}

impl KnowledgeLedger {
    pub open spec fn valid(self, id: InstanceId, node: NodeId) -> bool {
        &&& self.submitted.instance_id() == id
        &&& self.knows.instance_id() == id
        &&& self.revoked.instance_id() == id
        &&& self.succeeded.instance_id == id
        &&& self.succeeded.well_formed()
        &&& forall|e: TransferEvent| #[trigger]
            self.succeeded.contains(e) ==> self.submitted.dom().contains(e)
    }

    pub open spec fn extends(self, earlier: Self) -> bool {
        &&& self.submitted.instance_id() == earlier.submitted.instance_id()
        &&& self.knows.instance_id() == earlier.knows.instance_id()
        &&& self.revoked.instance_id() == earlier.revoked.instance_id()
        &&& self.succeeded.instance_id == earlier.succeeded.instance_id
        &&& earlier.submitted.map().submap_of(self.submitted.map())
        &&& earlier.knows.set().subset_of(self.knows.set())
        &&& earlier.succeeded.dom().subset_of(self.succeeded.dom())
        &&& revoked_submap(earlier.revoked, self.revoked)
    }

    pub open spec fn citations(self, node: NodeId) -> ISet<TransferEvent> {
        ISet::new(
            |e: TransferEvent|
                self.submitted.dom().contains(e) && self.knows.set().contains((node, e)),
        )
    }

    pub proof fn lemma_extends_refl(self)
        ensures
            self.extends(self),
    {
        broadcast use
            vstd::imap::group_imap_lemmas,
            vstd::iset::group_iset_lemmas,
            vstd::set::group_set_lemmas,
        ;

    }

    pub proof fn lemma_extends_trans(a: Self, b: Self, c: Self)
        requires
            b.extends(a),
            c.extends(b),
        ensures
            c.extends(a),
    {
        broadcast use
            vstd::imap::group_imap_lemmas,
            vstd::iset::group_iset_lemmas,
            vstd::set::group_set_lemmas,
        ;

        vstd::imap_lib::lemma_submap_of_trans(
            a.submitted.map(),
            b.submitted.map(),
            c.submitted.map(),
        );
    }

    pub proof fn lemma_extends_citations(earlier: Self, later: Self, node: NodeId)
        requires
            later.extends(earlier),
        ensures
            earlier.citations(node).subset_of(later.citations(node)),
    {
        broadcast use vstd::imap::group_imap_lemmas, vstd::iset::group_iset_lemmas;

    }

    pub proof fn empty(id: InstanceId) -> (tracked r: Self)
        ensures
            forall|node: NodeId| #[trigger] r.valid(id, node),
            r.submitted.map() == IMap::<
                TransferEvent,
                vericache_tokens::tracked::EventInfo<TransferDomain>,
            >::empty(),
            r.knows.set() == ISet::<(NodeId, TransferEvent)>::empty(),
            r.succeeded.witnesses == Map::<TransferEvent, Succeeded>::empty(),
            r.revoked.map() == IMap::<(SlotLoc, TransferShare), TransferEvent>::empty(),
    {
        Self {
            submitted: SubmittedMap::empty(id),
            knows: Knows::empty(id),
            succeeded: SucceededMap::empty(id),
            revoked: RevokedMap::empty(id),
        }
    }

    pub proof fn record_submitted(tracked &mut self, tracked receipt: Submitted)
        requires
            old(self).submitted.instance_id() == receipt.instance_id(),
        ensures
            final(self).extends(*old(self)),
            final(self).submitted.map() == old(self).submitted.map().insert(
                receipt.key(),
                receipt.value(),
            ),
            final(self).knows == old(self).knows,
            final(self).succeeded == old(self).succeeded,
            final(self).revoked == old(self).revoked,
            forall|node: NodeId|
                old(self).valid(receipt.instance_id(), node) ==> #[trigger] final(self).valid(
                    receipt.instance_id(),
                    node,
                ),
    {
        broadcast use
            vstd::imap::group_imap_lemmas,
            vstd::iset::group_iset_lemmas,
            vstd::set::group_set_lemmas,
        ;

        if self.submitted.dom().contains(receipt.key()) {
            let tracked prev = self.submitted.remove(receipt.key());
            receipt.agree(&prev);
        }
        self.submitted.insert(receipt);
        assert(self.submitted.map() =~= old(self).submitted.map().insert(
            receipt.key(),
            receipt.value(),
        ));
    }

    pub proof fn record_knows(tracked &mut self, tracked observation: Knows)
        requires
            old(self).knows.instance_id() == observation.instance_id(),
        ensures
            final(self).extends(*old(self)),
            final(self).knows.set() == old(self).knows.set().union(observation.set()),
            final(self).submitted == old(self).submitted,
            final(self).succeeded == old(self).succeeded,
            final(self).revoked == old(self).revoked,
            forall|node: NodeId|
                old(self).valid(observation.instance_id(), node) ==> #[trigger] final(self).valid(
                    observation.instance_id(),
                    node,
                ),
    {
        broadcast use
            vstd::imap::group_imap_lemmas,
            vstd::iset::group_iset_lemmas,
            vstd::set::group_set_lemmas,
        ;

        let id = observation.instance_id();
        let tracked mut prev = Knows::empty(id);
        vstd::modes::tracked_swap(&mut prev, &mut self.knows);
        let tracked mut entries = prev.into_map();
        entries.tracked_union_prefer_right(observation.into_map());
        self.knows = Knows::from_map(id, entries);
        assert(self.knows.set() =~= old(self).knows.set().union(observation.set()));
    }

    pub proof fn record_succeeded(tracked &mut self, tracked witness: Succeeded)
        requires
            old(self).succeeded.well_formed(),
            witness.instance_id() == old(self).succeeded.instance_id,
            old(self).submitted.dom().contains(witness.event()),
        ensures
            final(self).extends(*old(self)),
            final(self).submitted == old(self).submitted,
            final(self).knows == old(self).knows,
            final(self).revoked == old(self).revoked,
            final(self).succeeded.well_formed(),
            final(self).succeeded.witnesses == old(self).succeeded.witnesses.insert(
                witness.event(),
                witness,
            ),
            forall|node: NodeId|
                old(self).valid(witness.instance_id(), node) ==> #[trigger] final(self).valid(
                    witness.instance_id(),
                    node,
                ),
    {
        broadcast use
            vstd::imap::group_imap_lemmas,
            vstd::iset::group_iset_lemmas,
            vstd::map::group_map_lemmas,
            vstd::set::group_set_lemmas,
        ;

        self.succeeded.insert(witness);
        assert forall|node: NodeId|
            old(self).valid(witness.instance_id(), node) implies #[trigger] self.valid(
            witness.instance_id(),
            node,
        ) by {
            assert forall|e: TransferEvent| #[trigger]
                self.succeeded.contains(e) implies self.submitted.dom().contains(e) by {
                if e != witness.event() {
                    assert(old(self).succeeded.contains(e));
                }
            }
        }
    }

    pub proof fn record_revoked_map(tracked &mut self, tracked more: RevokedMap)
        requires
            old(self).revoked.instance_id() == more.instance_id(),
        ensures
            final(self).extends(*old(self)),
            final(self).revoked.map() == old(self).revoked.map().union_prefer_right(more.map()),
            revoked_submap(more, final(self).revoked),
            final(self).submitted == old(self).submitted,
            final(self).knows == old(self).knows,
            final(self).succeeded == old(self).succeeded,
            forall|node: NodeId|
                old(self).valid(more.instance_id(), node) ==> #[trigger] final(self).valid(
                    more.instance_id(),
                    node,
                ),
    {
        broadcast use
            vstd::imap::group_imap_lemmas,
            vstd::iset::group_iset_lemmas,
            vstd::set::group_set_lemmas,
        ;

        let id = more.instance_id();
        let tracked mut prev = RevokedMap::empty(id);
        vstd::modes::tracked_swap(&mut prev, &mut self.revoked);
        let tracked mut prev_map = prev.into_map();
        let tracked more_map = more.into_map();
        if exists|k: (SlotLoc, TransferShare)| #[trigger]
            prev_map.dom().contains(k) && more_map.dom().contains(k) && prev_map[k].value()
                != more_map[k].value() {
            let k = choose|k: (SlotLoc, TransferShare)| #[trigger]
                prev_map.dom().contains(k) && more_map.dom().contains(k) && prev_map[k].value()
                    != more_map[k].value();
            let tracked a = prev_map.tracked_borrow(k);
            let tracked b = more_map.tracked_borrow(k);
            a.agree(b);
            assert(false);
        }
        prev_map.tracked_union_prefer_right(more_map);
        self.revoked = RevokedMap::from_map(id, prev_map);
        assert(self.revoked.map() =~= old(self).revoked.map().union_prefer_right(more.map()));
    }
}

pub open spec fn event_succeeded(
    ledger: KnowledgeLedger,
    node: NodeId,
    event: TransferEvent,
) -> bool {
    if event.source.succeeds_on_observe() {
        ledger.citations(node).contains(event)
    } else {
        ledger.succeeded.contains(event)
    }
}

// ---------------------------------------------------------------------------
// VersionLedger (WriteOnceTokens<(NodeId, u64), Seq<u8>>)
// ---------------------------------------------------------------------------
pub tracked struct VersionLedger {
    pub ghost node: NodeId,
    pub tracked instance: WriteOnceTokens::Instance<VersionKey, Seq<u8>>,
    pub tracked unused: WriteOnceTokens::unused_set<VersionKey, Seq<u8>>,
    pub ghost next_version: u64,
}

impl VersionLedger {
    pub open spec fn instance_id(self) -> InstanceId {
        self.instance.id()
    }

    pub closed spec fn well_formed(self) -> bool {
        &&& self.next_version >= 1
        &&& self.unused.instance_id() == self.instance.id()
        &&& forall|v: u64|
            v >= self.next_version ==> #[trigger] self.unused.set().contains((self.node, v))
    }

    pub proof fn lemma_next_version_pos(self)
        requires
            self.well_formed(),
        ensures
            self.next_version >= 1,
    {
    }

    pub proof fn from_bootstrap(
        node: NodeId,
        tracked instance: WriteOnceTokens::Instance<VersionKey, Seq<u8>>,
        tracked unused: WriteOnceTokens::unused_set<VersionKey, Seq<u8>>,
    ) -> (tracked r: Self)
        requires
            unused.instance_id() == instance.id(),
            forall|v: u64| v >= 1 ==> #[trigger] unused.set().contains((node, v)),
        ensures
            r.well_formed(),
            r.node == node,
            r.instance_id() == instance.id(),
            r.next_version == 1,
    {
        Self { node, instance, unused, next_version: 1 }
    }

    pub proof fn initialize_for_node(node: NodeId) -> (tracked r: Self)
        ensures
            r.well_formed(),
            r.node == node,
            r.next_version == 1,
    {
        let tracked (Tracked(instance), Tracked(unused)) = WriteOnceTokens::Instance::<
            VersionKey,
            Seq<u8>,
        >::initialize();
        Self { node, instance, unused, next_version: 1 }
    }

    pub proof fn bind_fresh(
        tracked &mut self,
        version: VersionId,
        bytes: Seq<u8>,
    ) -> (tracked binding: VersionBinding)
        requires
            old(self).well_formed(),
            version.0 == old(self).next_version,
            old(self).next_version < u64::MAX,
        ensures
            final(self).well_formed(),
            final(self).node == old(self).node,
            final(self).instance_id() == old(self).instance_id(),
            final(self).next_version == old(self).next_version + 1,
            binding.instance_id() == old(self).instance_id(),
            binding.key() == (old(self).node, version.0),
            binding.value() == bytes,
    {
        broadcast use vstd::iset::group_iset_lemmas;

        let vk: VersionKey = (self.node, version.0);
        assert(self.unused.set().contains((self.node, version.0)));
        let tracked unused_key = self.unused.remove(vk);
        let tracked binding = self.instance.bind(vk, bytes, unused_key);
        self.next_version = (self.next_version + 1) as u64;
        assert forall|v: u64| v >= self.next_version implies #[trigger] self.unused.set().contains(
            (self.node, v),
        ) by {
            assert((self.node, v) != vk);
            assert(old(self).unused.set().contains((self.node, v)));
        }
        binding
    }

    pub proof fn duplicate_binding(tracked b: &VersionBinding) -> (tracked dup: VersionBinding)
        ensures
            dup == *b,
    {
        binding_duplicate(b)
    }

    pub proof fn lemma_binding_agree(tracked a: &VersionBinding, tracked b: &VersionBinding)
        requires
            a.instance_id() == b.instance_id(),
            a.key() == b.key(),
        ensures
            a.value() == b.value(),
    {
        binding_agree(a, b);
    }
}

// ---------------------------------------------------------------------------
// Inductive ValueCertificate & Replica Validity
// ---------------------------------------------------------------------------
#[cfg(verus_only)]
pub open spec fn effect_implies(
    actual: Effect<TransferDomain>,
    expected: Effect<TransferDomain>,
) -> bool {
    forall|input: Snapshot<TransferDomain>, output: Snapshot<TransferDomain>| #[trigger]
        actual(input, output) ==> expected(input, output)
}

pub ghost struct ShardPiece {
    pub source: ValueCertificate,
    pub source_slot: SlotRef,
    pub dst_offset: u64,
    pub share: Option<TransferShare>,
    pub writer: TransferEvent,
}

pub ghost enum ValueProof {
    DirectWrite,
    CopyHop { source: Box<ValueCertificate> },
    SliceCopyHop { source: Box<ValueCertificate>, source_slot: SlotRef },
    RemoteReadHop { source: Box<ValueCertificate>, source_slot: SlotRef, share: TransferShare },
    AssembledShards { pieces: Seq<ShardPiece> },
    ReadOnlySlab { slab: SlabId, row: u64 },
}

pub ghost struct ValueCertificate {
    pub slot: SlotRef,
    pub writer: TransferEvent,
    pub bytes: Seq<u8>,
    pub proof: ValueProof,
}

pub open spec fn source_slice_valid(source: ValueCertificate, source_slot: SlotRef) -> bool {
    &&& source_slot.well_formed()
    &&& source_slot.loc == source.slot.loc
    &&& source_slot.slot_len == source.slot.slot_len
    &&& source.slot.sub_offset <= source_slot.sub_offset
    &&& source_slot.sub_offset + source_slot.sub_len <= source.slot.sub_offset + source.slot.sub_len
}

pub open spec fn source_slice_bytes(source: ValueCertificate, source_slot: SlotRef) -> Seq<u8> {
    let rel = (source_slot.sub_offset - source.slot.sub_offset) as int;
    source.bytes.subrange(rel, rel + source_slot.sub_len as int)
}

pub open spec fn shards_contiguous(dst: SlotRef, pieces: Seq<ShardPiece>) -> bool {
    &&& pieces.len() > 0
    &&& pieces[0].dst_offset == 0
    &&& pieces.last().dst_offset + pieces.last().source_slot.sub_len == dst.sub_len
    &&& forall|p: int|
        0 <= p < pieces.len() ==> (#[trigger] pieces[p]).dst_offset + pieces[p].source_slot.sub_len
            <= dst.sub_len
    &&& forall|p: int, q: int|
        0 <= p && q == p + 1 && q < pieces.len() ==> (#[trigger] pieces[p]).dst_offset
            + pieces[p].source_slot.sub_len == (#[trigger] pieces[q]).dst_offset
}

#[cfg(verus_only)]
pub open spec fn submissions_match_history(ledger: KnowledgeLedger, h: TransferHistory) -> bool {
    forall|e: TransferEvent| #[trigger]
        ledger.submitted.dom().contains(e) ==> {
            let info = ledger.submitted.map()[e];
            &&& h.events.contains(e)
            &&& (h.access)(e) == info.access
            &&& (h.effect)(e) == info.effect
            &&& (h.read_guards)(e) == info.read_guards
            &&& forall|p: TransferEvent| #[trigger]
                info.preds.contains(p) == (h.happens_before)(p, e)
        }
}

#[cfg(verus_only)]
pub open spec fn revocations_match_history(ledger: KnowledgeLedger, h: TransferHistory) -> bool {
    forall|k: (SlotLoc, TransferShare)| #[trigger]
        ledger.revoked.dom().contains(k) ==> h.revoked.dom().contains(k) && h.revoked[k]
            == ledger.revoked.map()[k]
}

#[cfg(verus_only)]
pub open spec fn ledger_consistent_with_history(
    ledger: KnowledgeLedger,
    node: NodeId,
    h: TransferHistory,
    run: TransferRun,
) -> bool {
    &&& submissions_match_history(ledger, h)
    &&& revocations_match_history(ledger, h)
    &&& forall|e: TransferEvent| #[trigger]
        event_succeeded(ledger, node, e) ==> ledger.submitted.dom().contains(e) && (run.succeeded)(
            e,
        ) && (run.end)(e).is_some()
}

#[cfg(verus_only)]
pub open spec fn slot_holds_bytes(
    run: TransferRun,
    time: nat,
    slot: SlotRef,
    bytes: Seq<u8>,
) -> bool {
    &&& slot.well_formed()
    &&& bytes.len() == slot.sub_len
    &&& (run.memory)(time)(slot.loc).len() == slot.slot_len
    &&& (run.memory)(time)(slot.loc).subrange(
        slot.sub_offset as int,
        (slot.sub_offset + slot.sub_len) as int,
    ) == bytes
}

#[cfg(verus_only)]
pub open spec fn event_completed_in(
    e: TransferEvent,
    h: TransferHistory,
    run: TransferRun,
) -> bool {
    h.events.contains(e) && (run.succeeded)(e) && (run.end)(e).is_some()
}

#[cfg(verus_only)]
pub open spec fn proof_succeeded(
    cert: ValueCertificate,
    h: TransferHistory,
    run: TransferRun,
) -> bool
    decreases cert,
{
    match cert.proof {
        ValueProof::DirectWrite | ValueProof::ReadOnlySlab { .. } => {
            &&& event_completed_in(cert.writer, h, run)
            &&& (h.access)(cert.writer).writes.contains(cert.slot.loc)
            &&& effect_implies((h.effect)(cert.writer), splice_bytes(cert.slot, cert.bytes))
        },
        ValueProof::CopyHop { source } => {
            &&& event_completed_in(cert.writer, h, run)
            &&& source.slot.well_formed()
            &&& source.slot.sub_len == cert.slot.sub_len
            &&& (h.access)(cert.writer).reads.contains(source.slot.loc)
            &&& (h.access)(cert.writer).writes.contains(cert.slot.loc)
            &&& effect_implies((h.effect)(cert.writer), copy_effect(source.slot, cert.slot))
            &&& proof_succeeded(*source, h, run)
        },
        ValueProof::SliceCopyHop { source, source_slot } => {
            &&& event_completed_in(cert.writer, h, run)
            &&& source_slice_valid(*source, source_slot)
            &&& source_slot.sub_len == cert.slot.sub_len
            &&& (h.access)(cert.writer).reads.contains(source_slot.loc)
            &&& (h.access)(cert.writer).writes.contains(cert.slot.loc)
            &&& effect_implies((h.effect)(cert.writer), copy_effect(source_slot, cert.slot))
            &&& proof_succeeded(*source, h, run)
        },
        ValueProof::RemoteReadHop { source, source_slot, share } => {
            &&& event_completed_in(cert.writer, h, run)
            &&& source_slice_valid(*source, source_slot)
            &&& source_slot.sub_len == cert.slot.sub_len
            &&& (h.access)(cert.writer).reads.contains(source_slot.loc)
            &&& (h.access)(cert.writer).writes.contains(cert.slot.loc)
            &&& (h.read_guards)(cert.writer).dom().contains(source_slot.loc)
            &&& (h.read_guards)(cert.writer)[source_slot.loc] == share
            &&& effect_implies((h.effect)(cert.writer), copy_effect(source_slot, cert.slot))
            &&& proof_succeeded(*source, h, run)
        },
        ValueProof::AssembledShards { pieces } => {
            &&& cert.slot.is_full()
            &&& shards_contiguous(cert.slot, pieces)
            &&& pieces.last().writer == cert.writer
            &&& forall|p: int|
                0 <= p < pieces.len() ==> {
                    let piece = #[trigger] pieces[p];
                    let dst_sub = cert.slot.sub_slice(piece.dst_offset, piece.source_slot.sub_len);
                    &&& source_slice_valid(piece.source, piece.source_slot)
                    &&& event_completed_in(piece.writer, h, run)
                    &&& (h.access)(piece.writer).reads.contains(piece.source_slot.loc)
                    &&& (h.access)(piece.writer).writes.contains(cert.slot.loc)
                    &&& effect_implies(
                        (h.effect)(piece.writer),
                        copy_effect(piece.source_slot, dst_sub),
                    )
                    &&& proof_succeeded(piece.source, h, run)
                }
        },
    }
}

#[cfg(verus_only)]
pub open spec fn certificate_valid_in(
    cert: ValueCertificate,
    h: TransferHistory,
    run: TransferRun,
) -> bool {
    &&& proof_succeeded(cert, h, run)
    &&& event_completed_in(cert.writer, h, run)
    &&& slot_holds_bytes(run, (run.end)(cert.writer).unwrap(), cert.slot, cert.bytes)
}

#[cfg(verus_only)]
pub open spec fn recorded_writer_certified(
    cert: ValueCertificate,
    ledger: KnowledgeLedger,
    node: NodeId,
    h: TransferHistory,
) -> bool {
    let loc = cert.slot.loc;
    let w = cert.writer;
    &&& ledger.citations(node).contains(w)
    &&& (h.access)(w).writes.contains(loc)
    &&& forall|e: TransferEvent|
        ledger.submitted.dom().contains(e) && (#[trigger] (h.access)(e)).writes.contains(loc) && e
            != w ==> (h.happens_before)(e, w)
}

pub open spec fn complete_receipts(ledger: KnowledgeLedger) -> bool {
    forall|e: TransferEvent| #[trigger]
        ledger.submitted.dom().contains(e) ==> ledger.submitted.map()[e].preds.subset_of(
            ledger.submitted.dom(),
        )
}

#[verifier::opaque]
pub open spec fn replica_valid(
    ledger: KnowledgeLedger,
    node: NodeId,
    cert: ValueCertificate,
) -> bool {
    &&& event_succeeded(ledger, node, cert.writer)
    &&& ledger.citations(node).contains(cert.writer)
    &&& cert.slot.well_formed()
    &&& cert.bytes.len() == cert.slot.sub_len
    &&& forall|h: TransferHistory, run: TransferRun|
        reachable(h) && valid_run(h, run) && ledger_consistent_with_history(ledger, node, h, run)
            ==> #[trigger] certificate_valid_in(cert, h, run) && recorded_writer_certified(
            cert,
            ledger,
            node,
            h,
        )
}

pub open spec fn preserves_slot(
    before: KnowledgeLedger,
    after: KnowledgeLedger,
    loc: SlotLoc,
) -> bool {
    &&& after.extends(before)
    &&& forall|e: TransferEvent| #[trigger]
        after.submitted.dom().contains(e) && !before.submitted.dom().contains(e)
            ==> !after.submitted.map()[e].access.writes.contains(loc)
}

// ---------------------------------------------------------------------------
// Core Provenance Lemmas
// ---------------------------------------------------------------------------
#[cfg(verus_only)]
pub proof fn lemma_ledger_history_restrict(
    earlier: KnowledgeLedger,
    later: KnowledgeLedger,
    node: NodeId,
    h: TransferHistory,
    run: TransferRun,
)
    requires
        earlier.valid(earlier.submitted.instance_id(), node),
        later.extends(earlier),
        ledger_consistent_with_history(later, node, h, run),
    ensures
        ledger_consistent_with_history(earlier, node, h, run),
{
    broadcast use
        vstd::imap::group_imap_lemmas,
        vstd::iset::group_iset_lemmas,
        vstd::set::group_set_lemmas,
    ;

    KnowledgeLedger::lemma_extends_citations(earlier, later, node);
    assert forall|e: TransferEvent| #[trigger] earlier.submitted.dom().contains(e) implies {
        let info = earlier.submitted.map()[e];
        &&& h.events.contains(e) && (h.access)(e) == info.access && (h.effect)(e) == info.effect
            && (h.read_guards)(e) == info.read_guards
        &&& forall|p: TransferEvent| #[trigger] info.preds.contains(p) == (h.happens_before)(p, e)
    } by {
        assert(later.submitted.dom().contains(e));
        assert(earlier.submitted.map()[e] == later.submitted.map()[e]);
    }
    assert forall|k: (SlotLoc, TransferShare)| #[trigger]
        earlier.revoked.dom().contains(k) implies h.revoked.dom().contains(k) && h.revoked[k]
        == earlier.revoked.map()[k] by {
        assert(later.revoked.dom().contains(k));
        assert(earlier.revoked.map()[k] == later.revoked.map()[k]);
    }
    assert forall|e: TransferEvent| #[trigger]
        event_succeeded(earlier, node, e) implies earlier.submitted.dom().contains(e) && (
    run.succeeded)(e) && (run.end)(e).is_some() by {
        assert(event_succeeded(later, node, e));
    }
}

/// A failed completion from a fallible event source cannot certify a replica.
pub proof fn failed_io_cannot_certify(ledger: KnowledgeLedger, node: NodeId, cert: ValueCertificate)
    requires
        !cert.writer.source.succeeds_on_observe(),
        ledger.citations(node).contains(cert.writer),
        !ledger.succeeded.contains(cert.writer),
    ensures
        !event_succeeded(ledger, node, cert.writer),
        !replica_valid(ledger, node, cert),
{
    reveal(replica_valid);
}

/// A valid replica survives arbitrary later writes to disjoint locations
/// (including eviction and overwrite of intermediate source tiers).
pub proof fn replica_survives_disjoint_writes(
    before: KnowledgeLedger,
    after: KnowledgeLedger,
    node: NodeId,
    cert: ValueCertificate,
)
    requires
        before.valid(before.submitted.instance_id(), node),
        replica_valid(before, node, cert),
        preserves_slot(before, after, cert.slot.loc),
    ensures
        replica_valid(after, node, cert),
{
    broadcast use
        vstd::imap::group_imap_lemmas,
        vstd::iset::group_iset_lemmas,
        vstd::set::group_set_lemmas,
    ;

    reveal(replica_valid);
    KnowledgeLedger::lemma_extends_citations(before, after, node);
    assert forall|h: TransferHistory, run: TransferRun|
        reachable(h) && valid_run(h, run) && ledger_consistent_with_history(
            after,
            node,
            h,
            run,
        ) implies #[trigger] certificate_valid_in(cert, h, run) && recorded_writer_certified(
        cert,
        after,
        node,
        h,
    ) by {
        lemma_ledger_history_restrict(before, after, node, h, run);
        assert(certificate_valid_in(cert, h, run));
        assert(recorded_writer_certified(cert, before, node, h));
        let loc = cert.slot.loc;
        let w = cert.writer;
        assert forall|e: TransferEvent|
            after.submitted.dom().contains(e) && (#[trigger] (h.access)(e)).writes.contains(loc)
                && e != w implies (h.happens_before)(e, w) by {
            if !before.submitted.dom().contains(e) {
                assert(!after.submitted.map()[e].access.writes.contains(loc));
            }
        }
    }
}

/// Explicit corollary: overwriting a distinct source slot preserves the copied replica.
pub proof fn lemma_replica_survives_source_overwrite(
    before: KnowledgeLedger,
    after: KnowledgeLedger,
    node: NodeId,
    cert: ValueCertificate,
    src_loc: SlotLoc,
    overwrite_event: TransferEvent,
)
    requires
        before.valid(before.submitted.instance_id(), node),
        replica_valid(before, node, cert),
        after.extends(before),
        src_loc != cert.slot.loc,
        after.submitted.dom() == before.submitted.dom().insert(overwrite_event),
        after.submitted.map()[overwrite_event].access.writes == ISet::empty().insert(src_loc),
    ensures
        replica_valid(after, node, cert),
{
    broadcast use vstd::imap::group_imap_lemmas, vstd::iset::group_iset_lemmas;

    assert(preserves_slot(before, after, cert.slot.loc));
    replica_survives_disjoint_writes(before, after, node, cert);
}

pub proof fn lemma_replica_valid_basics(
    ledger: KnowledgeLedger,
    node: NodeId,
    cert: ValueCertificate,
)
    requires
        replica_valid(ledger, node, cert),
    ensures
        event_succeeded(ledger, node, cert.writer),
        ledger.citations(node).contains(cert.writer),
        cert.slot.well_formed(),
        cert.bytes.len() == cert.slot.sub_len,
{
    reveal(replica_valid);
}

#[cfg(verus_only)]
proof fn lemma_latest_recorded_writer(
    before: KnowledgeLedger,
    l: KnowledgeLedger,
    node: NodeId,
    cert: ValueCertificate,
    h: TransferHistory,
    run: TransferRun,
)
    requires
        reachable(h),
        ledger_consistent_with_history(l, node, h, run),
        complete_receipts(before),
        before.submitted.map().submap_of(l.submitted.map()),
        !before.submitted.dom().contains(cert.writer),
        l.submitted.dom().contains(cert.writer),
        l.citations(node).contains(cert.writer),
        l.submitted.map()[cert.writer].access.writes.contains(cert.slot.loc),
        forall|e: TransferEvent| #[trigger]
            l.submitted.dom().contains(e) && !before.submitted.dom().contains(e) && e != cert.writer
                ==> !l.submitted.map()[e].access.writes.contains(cert.slot.loc),
    ensures
        recorded_writer_certified(cert, l, node, h),
{
    broadcast use vstd::imap::group_imap_lemmas, vstd::iset::group_iset_lemmas;

    let w = cert.writer;
    let loc = cert.slot.loc;
    reachable_satisfies_invariant(h);
    assert((h.access)(w).writes.contains(loc));
    assert forall|e: TransferEvent|
        l.submitted.dom().contains(e) && (#[trigger] (h.access)(e)).writes.contains(loc) && e
            != w implies (h.happens_before)(e, w) by {
        assert(before.submitted.dom().contains(e));
        assert(!before.submitted.map()[e].preds.contains(w));
        assert(!(h.happens_before)(w, e));
        assert(conflict_at((h.access)(e), (h.access)(w), loc));
        assert(!(h.read_guards)(e).dom().contains(loc));
        assert(!(h.read_guards)(w).dom().contains(loc));
    }
}

#[cfg(verus_only)]
proof fn lemma_direct_or_slab_certifies_in_run(
    ledger: KnowledgeLedger,
    node: NodeId,
    h: TransferHistory,
    run: TransferRun,
    cert: ValueCertificate,
)
    requires
        reachable(h),
        valid_run(h, run),
        ledger_consistent_with_history(ledger, node, h, run),
        cert.proof is DirectWrite || cert.proof is ReadOnlySlab,
        cert.slot.well_formed(),
        cert.bytes.len() == cert.slot.sub_len,
        event_succeeded(ledger, node, cert.writer),
        ledger.submitted.dom().contains(cert.writer),
        ledger.submitted.map()[cert.writer].access.writes.contains(cert.slot.loc),
        effect_implies(
            ledger.submitted.map()[cert.writer].effect,
            splice_bytes(cert.slot, cert.bytes),
        ),
    ensures
        certificate_valid_in(cert, h, run),
{
    broadcast use vstd::imap::group_imap_lemmas, vstd::iset::group_iset_lemmas;

    let ev = cert.writer;
    every_event_isolated(h, run, ev);
    let input = restrict::<TransferDomain>((run.memory)((run.start)(ev)), (h.access)(ev).reads);
    let output = restrict::<TransferDomain>(
        (run.memory)((run.end)(ev).unwrap()),
        (h.access)(ev).writes,
    );
    assert(((h.effect)(ev))(input, output));
    assert(splice_bytes(cert.slot, cert.bytes)(input, output));
    assert(output[cert.slot.loc] == (run.memory)((run.end)(ev).unwrap())(cert.slot.loc));
}

/// Certify a `DirectWrite` (or `ReadOnlySlab`) replica once its write succeeded.
pub proof fn certify_direct_write(
    before: KnowledgeLedger,
    ledger: KnowledgeLedger,
    node: NodeId,
    writer: TransferEvent,
    slot: SlotRef,
    bytes: Seq<u8>,
) -> (cert: ValueCertificate)
    requires
        complete_receipts(before),
        !before.submitted.dom().contains(writer),
        before.submitted.map().submap_of(ledger.submitted.map()),
        ledger.submitted.dom() == before.submitted.dom().insert(writer),
        slot.well_formed(),
        bytes.len() == slot.sub_len,
        ledger.citations(node).contains(writer),
        event_succeeded(ledger, node, writer),
        ledger.submitted.map()[writer].access.writes.contains(slot.loc),
        effect_implies(ledger.submitted.map()[writer].effect, splice_bytes(slot, bytes)),
    ensures
        replica_valid(ledger, node, cert),
        cert == (ValueCertificate { slot, writer, bytes, proof: ValueProof::DirectWrite }),
{
    broadcast use vstd::imap::group_imap_lemmas, vstd::iset::group_iset_lemmas;

    reveal(replica_valid);
    let cert = ValueCertificate { slot, writer, bytes, proof: ValueProof::DirectWrite };
    assert forall|h: TransferHistory, run: TransferRun|
        reachable(h) && valid_run(h, run) && ledger_consistent_with_history(
            ledger,
            node,
            h,
            run,
        ) implies #[trigger] certificate_valid_in(cert, h, run) && recorded_writer_certified(
        cert,
        ledger,
        node,
        h,
    ) by {
        lemma_direct_or_slab_certifies_in_run(ledger, node, h, run, cert);
        lemma_latest_recorded_writer(before, ledger, node, cert, h, run);
    }
    cert
}

/// Certify an immutable `ReadOnlySlab` backing allocation.
pub proof fn certify_ro_slab(
    before: KnowledgeLedger,
    ledger: KnowledgeLedger,
    node: NodeId,
    slab: SlabId,
    row: u64,
    writer: TransferEvent,
    slot: SlotRef,
    bytes: Seq<u8>,
) -> (cert: ValueCertificate)
    requires
        complete_receipts(before),
        !before.submitted.dom().contains(writer),
        before.submitted.map().submap_of(ledger.submitted.map()),
        ledger.submitted.dom() == before.submitted.dom().insert(writer),
        slot.well_formed(),
        bytes.len() == slot.sub_len,
        ledger.citations(node).contains(writer),
        event_succeeded(ledger, node, writer),
        ledger.submitted.map()[writer].access.writes.contains(slot.loc),
        effect_implies(ledger.submitted.map()[writer].effect, splice_bytes(slot, bytes)),
    ensures
        replica_valid(ledger, node, cert),
        cert == (ValueCertificate {
            slot,
            writer,
            bytes,
            proof: ValueProof::ReadOnlySlab { slab, row },
        }),
{
    broadcast use vstd::imap::group_imap_lemmas, vstd::iset::group_iset_lemmas;

    reveal(replica_valid);
    let cert = ValueCertificate {
        slot,
        writer,
        bytes,
        proof: ValueProof::ReadOnlySlab { slab, row },
    };
    assert forall|h: TransferHistory, run: TransferRun|
        reachable(h) && valid_run(h, run) && ledger_consistent_with_history(
            ledger,
            node,
            h,
            run,
        ) implies #[trigger] certificate_valid_in(cert, h, run) && recorded_writer_certified(
        cert,
        ledger,
        node,
        h,
    ) by {
        lemma_direct_or_slab_certifies_in_run(ledger, node, h, run, cert);
        lemma_latest_recorded_writer(before, ledger, node, cert, h, run);
    }
    cert
}

#[cfg(verus_only)]
proof fn lemma_certified_read_observes_slice(
    cert: ValueCertificate,
    source_slot: SlotRef,
    h: TransferHistory,
    run: TransferRun,
    reader: TransferEvent,
)
    requires
        reachable(h),
        valid_run(h, run),
        certificate_valid_in(cert, h, run),
        source_slice_valid(cert, source_slot),
        h.events.contains(reader),
        (h.access)(reader).reads.contains(source_slot.loc),
        !(run.rejected_read)(reader, source_slot.loc),
        is_last(h.happens_before, writers_before(h, reader, cert.slot.loc), cert.writer),
    ensures
        slot_holds_bytes(
            run,
            (run.start)(reader),
            source_slot,
            source_slice_bytes(cert, source_slot),
        ),
{
    broadcast use vstd::iset::group_iset_lemmas;

    reachable_is_well_formed(h);
    let loc = cert.slot.loc;
    let writers = writers_before(h, reader, loc);
    read_returns_last_write(h, run, reader, loc);
    assert(writers.contains(cert.writer));
    assert(writers != ISet::<TransferEvent>::empty());
    let (last, end) = choose|last: TransferEvent, end: nat| #[trigger]
        is_last(h.happens_before, writers, last) && (run.end)(last) == Some(end) && value_at_start(
            run,
            reader,
            loc,
        ) == #[trigger] (run.memory)(end)(loc);
    if last != cert.writer {
        assert((h.happens_before)(last, cert.writer));
        assert((h.happens_before)(cert.writer, last));
        assert(!(h.happens_before)(last, last));
    }
    let mem = (run.memory)((run.start)(reader))(loc);
    assert(mem == (run.memory)((run.end)(cert.writer).unwrap())(loc));
    let rel = (source_slot.sub_offset - cert.slot.sub_offset) as int;
    assert(mem.subrange(
        source_slot.sub_offset as int,
        (source_slot.sub_offset + source_slot.sub_len) as int,
    ) =~= cert.bytes.subrange(rel, rel + source_slot.sub_len as int));
}

#[cfg(verus_only)]
proof fn lemma_local_copy_last_writer(
    before: KnowledgeLedger,
    after: KnowledgeLedger,
    node: NodeId,
    source: ValueCertificate,
    reader: TransferEvent,
    h: TransferHistory,
    run: TransferRun,
)
    requires
        ledger_consistent_with_history(after, node, h, run),
        recorded_writer_certified(source, before, node, h),
        before.submitted.map().submap_of(after.submitted.map()),
        after.submitted.dom().contains(reader),
        after.submitted.map()[reader].preds.subset_of(before.submitted.dom()),
        before.citations(node).subset_of(after.submitted.map()[reader].preds),
    ensures
        is_last(h.happens_before, writers_before(h, reader, source.slot.loc), source.writer),
{
    broadcast use vstd::imap::group_imap_lemmas, vstd::iset::group_iset_lemmas;

    let loc = source.slot.loc;
    let w = source.writer;
    assert(after.submitted.map()[reader].preds.contains(w));
    assert(after.submitted.dom().contains(w));
    assert forall|e: TransferEvent|
        writers_before(h, reader, loc).contains(e) && e != w implies #[trigger] (h.happens_before)(
        e,
        w,
    ) by {
        assert(after.submitted.map()[reader].preds.contains(e));
        assert(before.submitted.dom().contains(e));
        assert((h.access)(e).writes.contains(loc));
    }
}

#[cfg(verus_only)]
proof fn lemma_copy_effect_establishes_bytes(
    h: TransferHistory,
    run: TransferRun,
    writer: TransferEvent,
    source_slot: SlotRef,
    dst: SlotRef,
    expected: Seq<u8>,
)
    requires
        reachable(h),
        valid_run(h, run),
        event_completed_in(writer, h, run),
        (h.access)(writer).reads.contains(source_slot.loc),
        (h.access)(writer).writes.contains(dst.loc),
        effect_implies((h.effect)(writer), copy_effect(source_slot, dst)),
        dst.well_formed(),
        source_slot.sub_len == dst.sub_len,
        slot_holds_bytes(run, (run.start)(writer), source_slot, expected),
    ensures
        slot_holds_bytes(run, (run.end)(writer).unwrap(), dst, expected),
{
    broadcast use vstd::imap::group_imap_lemmas, vstd::iset::group_iset_lemmas;

    every_event_isolated(h, run, writer);
    let input = restrict::<TransferDomain>(
        (run.memory)((run.start)(writer)),
        (h.access)(writer).reads,
    );
    let output = restrict::<TransferDomain>(
        (run.memory)((run.end)(writer).unwrap()),
        (h.access)(writer).writes,
    );
    assert(((h.effect)(writer))(input, output));
    assert(copy_effect(source_slot, dst)(input, output));
    assert(input[source_slot.loc] == (run.memory)((run.start)(writer))(source_slot.loc));
    assert(output[dst.loc] == (run.memory)((run.end)(writer).unwrap())(dst.loc));
}

/// Certify a `SliceCopyHop` (or full-slot `CopyHop` when `source_slot == source.slot`).
pub proof fn certify_slice_copy_hop(
    before: KnowledgeLedger,
    after: KnowledgeLedger,
    node: NodeId,
    source: ValueCertificate,
    source_slot: SlotRef,
    writer: TransferEvent,
    dst: SlotRef,
    as_full_hop: bool,
) -> (cert: ValueCertificate)
    requires
        before.valid(before.submitted.instance_id(), node),
        complete_receipts(before),
        !before.submitted.dom().contains(writer),
        after.extends(before),
        replica_valid(before, node, source),
        source_slice_valid(source, source_slot),
        as_full_hop ==> source_slot == source.slot,
        dst.well_formed(),
        source_slot.sub_len == dst.sub_len,
        after.submitted.dom().contains(writer),
        after.citations(node).contains(writer),
        event_succeeded(after, node, writer),
        after.submitted.map()[writer].access.reads.contains(source_slot.loc),
        after.submitted.map()[writer].access.writes.contains(dst.loc),
        effect_implies(after.submitted.map()[writer].effect, copy_effect(source_slot, dst)),
        after.submitted.map()[writer].preds.subset_of(before.submitted.dom()),
        before.citations(node).subset_of(after.submitted.map()[writer].preds),
        forall|e: TransferEvent| #[trigger]
            after.submitted.dom().contains(e) && !before.submitted.dom().contains(e) && e != writer
                ==> !after.submitted.map()[e].access.writes.contains(dst.loc),
    ensures
        replica_valid(after, node, cert),
        cert.slot == dst,
        cert.writer == writer,
        cert.bytes == if as_full_hop {
            source.bytes
        } else {
            source_slice_bytes(source, source_slot)
        },
        cert.proof == if as_full_hop {
            ValueProof::CopyHop { source: Box::new(source) }
        } else {
            ValueProof::SliceCopyHop { source: Box::new(source), source_slot }
        },
{
    broadcast use vstd::imap::group_imap_lemmas, vstd::iset::group_iset_lemmas;

    reveal(replica_valid);
    let bytes = if as_full_hop {
        assert(source_slice_bytes(source, source_slot) =~= source.bytes);
        source.bytes
    } else {
        source_slice_bytes(source, source_slot)
    };
    let proof_tag = if as_full_hop {
        ValueProof::CopyHop { source: Box::new(source) }
    } else {
        ValueProof::SliceCopyHop { source: Box::new(source), source_slot }
    };
    let cert = ValueCertificate { slot: dst, writer, bytes, proof: proof_tag };
    assert forall|h: TransferHistory, run: TransferRun|
        reachable(h) && valid_run(h, run) && ledger_consistent_with_history(
            after,
            node,
            h,
            run,
        ) implies #[trigger] certificate_valid_in(cert, h, run) && recorded_writer_certified(
        cert,
        after,
        node,
        h,
    ) by {
        lemma_ledger_history_restrict(before, after, node, h, run);
        assert(certificate_valid_in(source, h, run));
        lemma_local_copy_last_writer(before, after, node, source, writer, h, run);
        assert(!(run.rejected_read)(writer, source_slot.loc));
        lemma_certified_read_observes_slice(source, source_slot, h, run, writer);
        lemma_copy_effect_establishes_bytes(h, run, writer, source_slot, dst, bytes);
        lemma_latest_recorded_writer(before, after, node, cert, h, run);
    }
    cert
}

#[cfg(verus_only)]
proof fn lemma_guarded_read_observes_slice(
    ledger: KnowledgeLedger,
    node: NodeId,
    h: TransferHistory,
    run: TransferRun,
    source: ValueCertificate,
    source_slot: SlotRef,
    share: TransferShare,
    reader: TransferEvent,
)
    requires
        reachable(h),
        valid_run(h, run),
        ledger_consistent_with_history(ledger, node, h, run),
        certificate_valid_in(source, h, run),
        source_slice_valid(source, source_slot),
        event_succeeded(ledger, node, reader),
        ledger.submitted.dom().contains(reader),
        ledger.submitted.dom().contains(source.writer),
        ledger.submitted.map()[reader].access.reads.contains(source_slot.loc),
        ledger.submitted.map()[reader].preds.contains(source.writer),
        ledger.submitted.map()[reader].preds.subset_of(ledger.submitted.dom()),
        ledger.submitted.map()[reader].read_guards.dom().contains(source_slot.loc),
        ledger.submitted.map()[reader].read_guards[source_slot.loc] == share,
        forall|e: TransferEvent| #[trigger]
            ledger.submitted.dom().contains(e) && ledger.submitted.map()[e].access.writes.contains(
                source_slot.loc,
            ) && e != source.writer ==> (ledger.submitted.map()[source.writer].preds.contains(e)
                || (ledger.revoked.dom().contains((source_slot.loc, share))
                && ledger.submitted.map()[e].preds.contains(
                ledger.revoked.map()[(source_slot.loc, share)],
            ))),
    ensures
        slot_holds_bytes(
            run,
            (run.start)(reader),
            source_slot,
            source_slice_bytes(source, source_slot),
        ),
{
    broadcast use vstd::imap::group_imap_lemmas, vstd::iset::group_iset_lemmas;

    let loc = source_slot.loc;
    let w = source.writer;
    assert forall|e: TransferEvent| #[trigger]
        writers_before(h, reader, loc).contains(e) && e != w implies ((h.happens_before)(e, w)
        || read_fenced_before(h, reader, e, loc)) by {
        assert(ledger.submitted.map()[reader].preds.contains(e));
        assert(ledger.submitted.dom().contains(e));
        if !ledger.submitted.map()[w].preds.contains(e) {
            let key = (loc, share);
            let fence = ledger.revoked.map()[key];
            assert(h.revoked.dom().contains(key));
            assert(h.revoked[key] == fence);
            assert((h.happens_before)(fence, e));
        }
    }
    lemma_guarded_read_observes_writer(h, run, reader, w, loc);
    let mem = (run.memory)((run.start)(reader))(loc);
    let rel = (source_slot.sub_offset - source.slot.sub_offset) as int;
    assert(mem.subrange(
        source_slot.sub_offset as int,
        (source_slot.sub_offset + source_slot.sub_len) as int,
    ) =~= source.bytes.subrange(rel, rel + source_slot.sub_len as int));
}

/// Certify a `RemoteReadHop` guarded by an RDMA share (sound even if the donor
/// unilaterally revoked the share and overwrote the source slot concurrently).
pub proof fn certify_remote_read_hop(
    before: KnowledgeLedger,
    after: KnowledgeLedger,
    node: NodeId,
    source: ValueCertificate,
    source_slot: SlotRef,
    share: TransferShare,
    writer: TransferEvent,
    dst: SlotRef,
) -> (cert: ValueCertificate)
    requires
        before.valid(before.submitted.instance_id(), node),
        after.extends(before),
        replica_valid(before, node, source),
        source_slice_valid(source, source_slot),
        dst.well_formed(),
        source_slot.sub_len == dst.sub_len,
        after.submitted.dom().contains(writer),
        after.submitted.dom().contains(source.writer),
        after.citations(node).contains(writer),
        event_succeeded(after, node, writer),
        after.submitted.map()[writer].access.reads.contains(source_slot.loc),
        after.submitted.map()[writer].access.writes.contains(dst.loc),
        after.submitted.map()[writer].preds.contains(source.writer),
        after.submitted.map()[writer].preds.subset_of(after.submitted.dom()),
        after.submitted.map()[writer].read_guards.dom().contains(source_slot.loc),
        after.submitted.map()[writer].read_guards[source_slot.loc] == share,
        effect_implies(after.submitted.map()[writer].effect, copy_effect(source_slot, dst)),
        forall|e: TransferEvent| #[trigger]
            after.submitted.dom().contains(e) && after.submitted.map()[e].access.writes.contains(
                source_slot.loc,
            ) && e != source.writer ==> (after.submitted.map()[source.writer].preds.contains(e) || (
            after.revoked.dom().contains((source_slot.loc, share))
                && after.submitted.map()[e].preds.contains(
                after.revoked.map()[(source_slot.loc, share)],
            ))),
        forall|e: TransferEvent| #[trigger]
            after.submitted.dom().contains(e) && after.submitted.map()[e].access.writes.contains(
                dst.loc,
            ) && e != writer ==> after.submitted.map()[writer].preds.contains(e),
    ensures
        replica_valid(after, node, cert),
        cert == (ValueCertificate {
            slot: dst,
            writer,
            bytes: source_slice_bytes(source, source_slot),
            proof: ValueProof::RemoteReadHop { source: Box::new(source), source_slot, share },
        }),
{
    broadcast use vstd::imap::group_imap_lemmas, vstd::iset::group_iset_lemmas;

    reveal(replica_valid);
    let bytes = source_slice_bytes(source, source_slot);
    let cert = ValueCertificate {
        slot: dst,
        writer,
        bytes,
        proof: ValueProof::RemoteReadHop { source: Box::new(source), source_slot, share },
    };
    assert forall|h: TransferHistory, run: TransferRun|
        reachable(h) && valid_run(h, run) && ledger_consistent_with_history(
            after,
            node,
            h,
            run,
        ) implies #[trigger] certificate_valid_in(cert, h, run) && recorded_writer_certified(
        cert,
        after,
        node,
        h,
    ) by {
        lemma_ledger_history_restrict(before, after, node, h, run);
        assert(certificate_valid_in(source, h, run));
        lemma_guarded_read_observes_slice(after, node, h, run, source, source_slot, share, writer);
        lemma_copy_effect_establishes_bytes(h, run, writer, source_slot, dst, bytes);
        assert forall|e: TransferEvent|
            after.submitted.dom().contains(e) && (#[trigger] (h.access)(e)).writes.contains(dst.loc)
                && e != writer implies (h.happens_before)(e, writer) by {
            assert(after.submitted.map()[writer].preds.contains(e));
        }
    }
    cert
}

#[cfg(verus_only)]
proof fn lemma_assembled_step_splice(
    h: TransferHistory,
    run: TransferRun,
    prev_writer: TransferEvent,
    w: TransferEvent,
    dst: SlotRef,
    bytes: Seq<u8>,
    off: int,
    end_off: int,
    input: IMap<SlotLoc, Seq<u8>>,
    mem: Seq<u8>,
)
    requires
        reachable(h),
        valid_run(h, run),
        (h.access)(w).reads.contains(dst.loc),
        !(run.rejected_read)(w, dst.loc),
        (run.end)(w) is Some,
        (run.end)(prev_writer) is Some,
        is_last(h.happens_before, writers_before(h, w, dst.loc), prev_writer),
        input == restrict::<TransferDomain>((run.memory)((run.start)(w)), (h.access)(w).reads),
        0 < off <= end_off <= dst.slot_len,
        bytes.len() == dst.slot_len,
        mem.len() == dst.slot_len,
        (run.memory)((run.end)(prev_writer).unwrap())(dst.loc).len() == dst.slot_len,
        (run.memory)((run.end)(prev_writer).unwrap())(dst.loc).subrange(0, off) == bytes.subrange(
            0,
            off,
        ),
        input[dst.loc].len() == dst.slot_len ==> mem.subrange(0, off) == input[dst.loc].subrange(
            0,
            off,
        ),
        mem.subrange(off, end_off) == bytes.subrange(off, end_off),
    ensures
        mem.subrange(0, end_off) == bytes.subrange(0, end_off),
{
    broadcast use vstd::imap::group_imap_lemmas, vstd::iset::group_iset_lemmas;

    reachable_is_well_formed(h);
    read_returns_last_write(h, run, w, dst.loc);
    let writers = writers_before(h, w, dst.loc);
    assert(writers.contains(prev_writer));
    assert(writers != ISet::<TransferEvent>::empty());
    let (last, end) = choose|last: TransferEvent, end: nat| #[trigger]
        is_last(h.happens_before, writers, last) && (run.end)(last) == Some(end) && value_at_start(
            run,
            w,
            dst.loc,
        ) == #[trigger] (run.memory)(end)(dst.loc);
    if last != prev_writer {
        assert((h.happens_before)(last, prev_writer));
        assert((h.happens_before)(prev_writer, last));
        assert(!(h.happens_before)(last, last));
    }
    assert(input[dst.loc] == (run.memory)((run.end)(prev_writer).unwrap())(dst.loc));
    assert(mem.subrange(0, off) == bytes.subrange(0, off));
    assert(mem.subrange(0, off) + mem.subrange(off, end_off) =~= mem.subrange(0, end_off));
    assert(bytes.subrange(0, off) + bytes.subrange(off, end_off) =~= bytes.subrange(0, end_off));
}

#[cfg(verus_only)]
pub open spec fn shard_pieces_valid(
    ledger: KnowledgeLedger,
    node: NodeId,
    h: TransferHistory,
    run: TransferRun,
    pieces: Seq<ShardPiece>,
    dst: SlotRef,
    bytes: Seq<u8>,
) -> bool {
    &&& forall|p: int|
        0 <= p < pieces.len() ==> {
            let piece = #[trigger] pieces[p];
            let dst_sub = dst.sub_slice(piece.dst_offset, piece.source_slot.sub_len);
            &&& source_slice_valid(piece.source, piece.source_slot)
            &&& certificate_valid_in(piece.source, h, run)
            &&& source_slice_bytes(piece.source, piece.source_slot) == bytes.subrange(
                piece.dst_offset as int,
                (piece.dst_offset + piece.source_slot.sub_len) as int,
            )
            &&& event_succeeded(ledger, node, piece.writer)
            &&& ledger.submitted.dom().contains(piece.writer)
            &&& ledger.submitted.map()[piece.writer].access.reads.contains(piece.source_slot.loc)
            &&& ledger.submitted.map()[piece.writer].access.writes.contains(dst.loc)
            &&& effect_implies(
                ledger.submitted.map()[piece.writer].effect,
                copy_effect(piece.source_slot, dst_sub),
            )
            &&& slot_holds_bytes(
                run,
                (run.start)(piece.writer),
                piece.source_slot,
                source_slice_bytes(piece.source, piece.source_slot),
            )
            &&& (p > 0 && !dst_sub.is_full()
                ==> ledger.submitted.map()[piece.writer].access.reads.contains(dst.loc))
        }
    &&& forall|p: int, q: int|
        0 <= p && q == p + 1 && q < pieces.len() ==> is_last(
            h.happens_before,
            writers_before(h, (#[trigger] pieces[q]).writer, dst.loc),
            (#[trigger] pieces[p]).writer,
        )
}

#[cfg(verus_only)]
proof fn lemma_assembled_prefix(
    ledger: KnowledgeLedger,
    node: NodeId,
    h: TransferHistory,
    run: TransferRun,
    pieces: Seq<ShardPiece>,
    dst: SlotRef,
    bytes: Seq<u8>,
    k: int,
)
    requires
        reachable(h),
        valid_run(h, run),
        ledger_consistent_with_history(ledger, node, h, run),
        dst.is_full(),
        dst.slot_len == bytes.len(),
        shards_contiguous(dst, pieces),
        1 <= k <= pieces.len(),
        shard_pieces_valid(ledger, node, h, run, pieces, dst, bytes),
    ensures
        ({
            let w = pieces[k - 1].writer;
            let end_off = (pieces[k - 1].dst_offset + pieces[k - 1].source_slot.sub_len) as int;
            let mem = (run.memory)((run.end)(w).unwrap())(dst.loc);
            mem.len() == dst.slot_len && mem.subrange(0, end_off) == bytes.subrange(0, end_off)
        }),
    decreases k,
{
    broadcast use vstd::imap::group_imap_lemmas, vstd::iset::group_iset_lemmas;

    let piece = pieces[k - 1];
    let w = piece.writer;
    let dst_sub = dst.sub_slice(piece.dst_offset, piece.source_slot.sub_len);
    let off = piece.dst_offset as int;
    let end_off = (piece.dst_offset + piece.source_slot.sub_len) as int;
    every_event_isolated(h, run, w);
    let input = restrict::<TransferDomain>((run.memory)((run.start)(w)), (h.access)(w).reads);
    let output = restrict::<TransferDomain>(
        (run.memory)((run.end)(w).unwrap()),
        (h.access)(w).writes,
    );
    assert(((h.effect)(w))(input, output));
    assert(copy_effect(piece.source_slot, dst_sub)(input, output));
    let mem = (run.memory)((run.end)(w).unwrap())(dst.loc);
    assert(mem == output[dst.loc]);
    assert(mem.subrange(off, end_off) == bytes.subrange(off, end_off));
    if k == 1 {
        assert(off == 0);
    } else {
        lemma_assembled_prefix(ledger, node, h, run, pieces, dst, bytes, k - 1);
        let prev = pieces[k - 2];
        assert(prev.dst_offset + prev.source_slot.sub_len == piece.dst_offset);
        if off > 0 {
            assert(!dst_sub.is_full());
            lemma_assembled_step_splice(
                h,
                run,
                prev.writer,
                w,
                dst,
                bytes,
                off,
                end_off,
                input,
                mem,
            );
        }
    }
}

/// Certify a multi-shard `AssembledShards` replica from contiguous shard pulls.
pub proof fn certify_assembled_shards(
    ledger: KnowledgeLedger,
    node: NodeId,
    pieces: Seq<ShardPiece>,
    dst: SlotRef,
    bytes: Seq<u8>,
) -> (cert: ValueCertificate)
    requires
        dst.is_full(),
        dst.slot_len == bytes.len(),
        shards_contiguous(dst, pieces),
        ledger.citations(node).contains(pieces.last().writer),
        event_succeeded(ledger, node, pieces.last().writer),
        forall|h: TransferHistory, run: TransferRun|
            reachable(h) && valid_run(h, run) && #[trigger] ledger_consistent_with_history(
                ledger,
                node,
                h,
                run,
            ) ==> shard_pieces_valid(ledger, node, h, run, pieces, dst, bytes),
        forall|e: TransferEvent| #[trigger]
            ledger.submitted.dom().contains(e) && ledger.submitted.map()[e].access.writes.contains(
                dst.loc,
            ) && e != pieces.last().writer
                ==> ledger.submitted.map()[pieces.last().writer].preds.contains(e),
    ensures
        replica_valid(ledger, node, cert),
        cert == (ValueCertificate {
            slot: dst,
            writer: pieces.last().writer,
            bytes,
            proof: ValueProof::AssembledShards { pieces },
        }),
{
    broadcast use vstd::imap::group_imap_lemmas, vstd::iset::group_iset_lemmas;

    reveal(replica_valid);
    let last_w = pieces.last().writer;
    let cert = ValueCertificate {
        slot: dst,
        writer: last_w,
        bytes,
        proof: ValueProof::AssembledShards { pieces },
    };
    assert forall|h: TransferHistory, run: TransferRun|
        reachable(h) && valid_run(h, run) && ledger_consistent_with_history(
            ledger,
            node,
            h,
            run,
        ) implies #[trigger] certificate_valid_in(cert, h, run) && recorded_writer_certified(
        cert,
        ledger,
        node,
        h,
    ) by {
        lemma_assembled_prefix(ledger, node, h, run, pieces, dst, bytes, pieces.len() as int);
        let mem = (run.memory)((run.end)(last_w).unwrap())(dst.loc);
        assert(mem.subrange(0, dst.slot_len as int) =~= bytes);
        assert forall|e: TransferEvent|
            ledger.submitted.dom().contains(e) && (#[trigger] (h.access)(e)).writes.contains(
                dst.loc,
            ) && e != last_w implies (h.happens_before)(e, last_w) by {
            assert(ledger.submitted.map()[last_w].preds.contains(e));
        }
    }
    cert
}

// ---------------------------------------------------------------------------
// PendingWriteProof (opaque boundary for SlotTable / SlotMonitor)
// ---------------------------------------------------------------------------
pub ghost struct PendingWriteProof {
    pub certificate: ValueCertificate,
    pub writer: TransferEvent,
}

impl PendingWriteProof {
    pub open spec fn observed(self, l: KnowledgeLedger, node: NodeId) -> bool {
        l.citations(node).contains(self.writer) && event_succeeded(l, node, self.writer)
    }

    #[verifier::opaque]
    pub open spec fn pending(self, l: KnowledgeLedger, node: NodeId) -> bool {
        &&& self.certificate.writer == self.writer
        &&& forall|after: KnowledgeLedger|
            preserves_slot(l, after, self.certificate.slot.loc) && #[trigger] self.observed(
                after,
                node,
            ) ==> replica_valid(after, node, self.certificate)
    }

    pub proof fn preserve(self, before: KnowledgeLedger, after: KnowledgeLedger, node: NodeId)
        requires
            self.pending(before, node),
            preserves_slot(before, after, self.certificate.slot.loc),
        ensures
            self.pending(after, node),
    {
        broadcast use vstd::imap::group_imap_lemmas, vstd::iset::group_iset_lemmas;

        reveal(PendingWriteProof::pending);
        assert forall|later: KnowledgeLedger|
            preserves_slot(after, later, self.certificate.slot.loc) && #[trigger] self.observed(
                later,
                node,
            ) implies replica_valid(later, node, self.certificate) by {
            KnowledgeLedger::lemma_extends_trans(before, after, later);
            assert forall|e: TransferEvent| #[trigger]
                later.submitted.dom().contains(e) && !before.submitted.dom().contains(
                    e,
                ) implies !later.submitted.map()[e].access.writes.contains(
                self.certificate.slot.loc,
            ) by {
                if after.submitted.dom().contains(e) {
                    assert(after.submitted.map()[e] == later.submitted.map()[e]);
                }
            }
            assert(preserves_slot(before, later, self.certificate.slot.loc));
        }
    }

    pub proof fn certify(self, l: KnowledgeLedger, node: NodeId) -> (cert: ValueCertificate)
        requires
            self.pending(l, node),
            self.observed(l, node),
        ensures
            cert == self.certificate,
            replica_valid(l, node, cert),
    {
        reveal(PendingWriteProof::pending);
        l.lemma_extends_refl();
        assert(preserves_slot(l, l, self.certificate.slot.loc));
        self.certificate
    }

    /// Construct a `PendingWriteProof` from an already-certified `ValueCertificate`.
    pub proof fn from_certified(l: KnowledgeLedger, node: NodeId, cert: ValueCertificate) -> (p:
        Self)
        requires
            l.valid(l.submitted.instance_id(), node),
            replica_valid(l, node, cert),
        ensures
            p.certificate == cert,
            p.writer == cert.writer,
            p.pending(l, node),
    {
        reveal(PendingWriteProof::pending);
        let p = PendingWriteProof { certificate: cert, writer: cert.writer };
        assert forall|after: KnowledgeLedger|
            preserves_slot(l, after, cert.slot.loc) && #[trigger] p.observed(
                after,
                node,
            ) implies replica_valid(after, node, cert) by {
            replica_survives_disjoint_writes(l, after, node, cert);
        }
        p
    }

    /// Construct a `PendingWriteProof` for a newly submitted `DirectWrite` event.
    pub proof fn from_direct_write(
        before: KnowledgeLedger,
        after: KnowledgeLedger,
        node: NodeId,
        writer: TransferEvent,
        slot: SlotRef,
        bytes: Seq<u8>,
    ) -> (p: Self)
        requires
            complete_receipts(before),
            !before.submitted.dom().contains(writer),
            after.extends(before),
            after.submitted.dom() == before.submitted.dom().insert(writer),
            slot.well_formed(),
            bytes.len() == slot.sub_len,
            after.submitted.map()[writer].access.writes.contains(slot.loc),
            effect_implies(after.submitted.map()[writer].effect, splice_bytes(slot, bytes)),
        ensures
            p.certificate == (ValueCertificate {
                slot,
                writer,
                bytes,
                proof: ValueProof::DirectWrite,
            }),
            p.writer == writer,
            p.pending(after, node),
    {
        broadcast use vstd::imap::group_imap_lemmas, vstd::iset::group_iset_lemmas;

        reveal(PendingWriteProof::pending);
        reveal(replica_valid);
        let cert = ValueCertificate { slot, writer, bytes, proof: ValueProof::DirectWrite };
        let p = PendingWriteProof { certificate: cert, writer };
        assert forall|later: KnowledgeLedger|
            preserves_slot(after, later, slot.loc) && #[trigger] p.observed(
                later,
                node,
            ) implies replica_valid(later, node, cert) by {
            KnowledgeLedger::lemma_extends_trans(before, after, later);
            assert(later.submitted.dom().contains(writer));
            assert(later.submitted.map()[writer] == after.submitted.map()[writer]);
            assert forall|e: TransferEvent| #[trigger]
                later.submitted.dom().contains(e) && !before.submitted.dom().contains(e) && e
                    != writer implies !later.submitted.map()[e].access.writes.contains(
                slot.loc,
            ) by {
                assert(!after.submitted.dom().contains(e));
            }
            assert forall|h: TransferHistory, run: TransferRun|
                reachable(h) && valid_run(h, run) && ledger_consistent_with_history(
                    later,
                    node,
                    h,
                    run,
                ) implies #[trigger] certificate_valid_in(cert, h, run)
                && recorded_writer_certified(cert, later, node, h) by {
                lemma_direct_or_slab_certifies_in_run(later, node, h, run, cert);
                lemma_latest_recorded_writer(before, later, node, cert, h, run);
            }
        }
        p
    }

    /// Construct a `PendingWriteProof` for a newly submitted `CopyHop` / `SliceCopyHop`.
    pub proof fn from_slice_copy_hop(
        before: KnowledgeLedger,
        after: KnowledgeLedger,
        node: NodeId,
        source: ValueCertificate,
        source_slot: SlotRef,
        writer: TransferEvent,
        dst: SlotRef,
        as_full_hop: bool,
    ) -> (p: Self)
        requires
            before.valid(before.submitted.instance_id(), node),
            complete_receipts(before),
            !before.submitted.dom().contains(writer),
            after.extends(before),
            after.submitted.dom() == before.submitted.dom().insert(writer),
            replica_valid(before, node, source),
            source_slice_valid(source, source_slot),
            as_full_hop ==> source_slot == source.slot,
            dst.well_formed(),
            source_slot.sub_len == dst.sub_len,
            after.submitted.map()[writer].access.reads.contains(source_slot.loc),
            after.submitted.map()[writer].access.writes.contains(dst.loc),
            effect_implies(after.submitted.map()[writer].effect, copy_effect(source_slot, dst)),
            after.submitted.map()[writer].preds.subset_of(before.submitted.dom()),
            before.citations(node).subset_of(after.submitted.map()[writer].preds),
        ensures
            p.certificate.slot == dst,
            p.certificate.writer == writer,
            p.writer == writer,
            p.certificate.bytes == if as_full_hop {
                source.bytes
            } else {
                source_slice_bytes(source, source_slot)
            },
            p.pending(after, node),
    {
        broadcast use vstd::imap::group_imap_lemmas, vstd::iset::group_iset_lemmas;

        reveal(PendingWriteProof::pending);
        let bytes = if as_full_hop {
            reveal(replica_valid);
            assert(source.bytes.len() == source.slot.sub_len);
            assert(source_slice_bytes(source, source_slot) =~= source.bytes);
            source.bytes
        } else {
            source_slice_bytes(source, source_slot)
        };
        let proof_tag = if as_full_hop {
            ValueProof::CopyHop { source: Box::new(source) }
        } else {
            ValueProof::SliceCopyHop { source: Box::new(source), source_slot }
        };
        let cert = ValueCertificate { slot: dst, writer, bytes, proof: proof_tag };
        let p = PendingWriteProof { certificate: cert, writer };
        assert forall|later: KnowledgeLedger|
            preserves_slot(after, later, dst.loc) && #[trigger] p.observed(
                later,
                node,
            ) implies replica_valid(later, node, cert) by {
            KnowledgeLedger::lemma_extends_trans(before, after, later);
            assert(later.submitted.dom().contains(writer));
            assert(later.submitted.map()[writer] == after.submitted.map()[writer]);
            assert forall|e: TransferEvent| #[trigger]
                later.submitted.dom().contains(e) && !before.submitted.dom().contains(e) && e
                    != writer implies !later.submitted.map()[e].access.writes.contains(dst.loc) by {
                assert(!after.submitted.dom().contains(e));
            }
            let c2 = certify_slice_copy_hop(
                before,
                later,
                node,
                source,
                source_slot,
                writer,
                dst,
                as_full_hop,
            );
            assert(c2 == cert);
        }
        p
    }
}

pub proof fn lemma_complete_receipts_insert(
    before: KnowledgeLedger,
    after: KnowledgeLedger,
    event: TransferEvent,
)
    requires
        complete_receipts(before),
        after.submitted.map() == before.submitted.map().insert(event, after.submitted.map()[event]),
        after.submitted.map()[event].preds.subset_of(before.submitted.dom()),
    ensures
        complete_receipts(after),
{
    broadcast use vstd::imap::group_imap_lemmas, vstd::iset::group_iset_lemmas;

    assert forall|e: TransferEvent| #[trigger]
        after.submitted.dom().contains(e) implies after.submitted.map()[e].preds.subset_of(
        after.submitted.dom(),
    ) by {
        if e != event {
            assert(before.submitted.dom().contains(e));
            assert(before.submitted.map()[e].preds.subset_of(before.submitted.dom()));
        }
    }
}

pub proof fn lemma_closure_from_subset(
    infos: IMap<TransferEvent, vericache_tokens::tracked::EventInfo<TransferDomain>>,
    seed: ISet<TransferEvent>,
)
    requires
        seed.subset_of(infos.dom()),
        forall|e: TransferEvent| #[trigger]
            infos.dom().contains(e) ==> infos[e].preds.subset_of(infos.dom()),
    ensures
        vericache_tokens::tracked::closure_from(infos, seed).subset_of(infos.dom()),
{
    broadcast use vstd::imap::group_imap_lemmas, vstd::iset::group_iset_lemmas;

    let cl = vericache_tokens::tracked::closure_from(infos, seed);
    assert forall|x: TransferEvent| #[trigger] cl.contains(x) implies infos.dom().contains(x) by {
        if !seed.contains(x) {
            let member = choose|m: TransferEvent|
                seed.contains(m) && #[trigger] infos[m].preds.contains(x);
            assert(infos.dom().contains(member));
            assert(infos[member].preds.subset_of(infos.dom()));
        }
    }
}

} // verus!
