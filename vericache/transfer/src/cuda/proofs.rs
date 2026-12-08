use super::*;
#[cfg(not(verus_only))]
use foundation::tracked::EventInfo;

verus! {

broadcast use {vstd::imap::group_imap_lemmas, vstd::iset::group_iset_lemmas};
// Submitted receipts are persistent. The vstd token-map container is linear.
// Keep the finite receipts alongside it so a shared borrow can copy a snapshot.

pub(super) open spec fn receipt_values(receipts: Seq<Submitted>, n: nat) -> IMap<
    TransferEvent,
    EventInfo<TransferDomain>,
>
    recommends
        n <= receipts.len(),
    decreases n,
{
    if n == 0 {
        IMap::empty()
    } else {
        let receipt = receipts[n - 1];
        receipt_values(receipts, (n - 1) as nat).insert(receipt.key(), receipt.value())
    }
}

pub(super) open spec fn valid_receipts(receipts: Seq<Submitted>, infos: SubmittedMap) -> bool {
    &&& receipt_values(receipts, receipts.len()) == infos.map()
    &&& forall|i: int|
        0 <= i < receipts.len() ==> #[trigger] receipts[i].instance_id() == infos.instance_id()
}

pub(super) proof fn append_receipt_values(left: Seq<Submitted>, right: Seq<Submitted>, n: nat)
    requires
        n <= right.len(),
    ensures
        receipt_values(left + right.take(n as int), left.len() + n) == receipt_values(
            left,
            left.len(),
        ).union_prefer_right(receipt_values(right, n)),
    decreases n,
{
    broadcast use vstd::seq::group_seq_axioms;

    if n == 0 {
        assert(left + right.take(0) =~= left);
        assert(receipt_values(left, left.len()).union_prefer_right(IMap::empty())
            =~= receipt_values(left, left.len()));
    } else {
        append_receipt_values(left, right, (n - 1) as nat);
        let shorter = left + right.take(n - 1);
        let longer = left + right.take(n as int);
        same_prefix(shorter, longer, left.len() + (n - 1) as nat);
        assert(longer[left.len() + n - 1] == right[n - 1]);
        assert(receipt_values(longer, left.len() + n) =~= receipt_values(
            left,
            left.len(),
        ).union_prefer_right(receipt_values(right, n)));
    }
}

proof fn same_prefix(a: Seq<Submitted>, b: Seq<Submitted>, n: nat)
    requires
        n <= a.len(),
        n <= b.len(),
        forall|i: int| 0 <= i < n ==> #[trigger] a[i] == b[i],
    ensures
        receipt_values(a, n) == receipt_values(b, n),
    decreases n,
{
    if n > 0 {
        same_prefix(a, b, (n - 1) as nat);
    }
}

pub(super) proof fn append_receipts(
    tracked src: &Seq<Submitted>,
    n: nat,
    tracked dst: &mut Seq<Submitted>,
    tracked infos: &mut SubmittedMap,
)
    requires
        n <= src.len(),
        forall|i: int| 0 <= i < n ==> #[trigger] src[i].instance_id() == old(infos).instance_id(),
    ensures
        *final(dst) == *old(dst) + src.take(n as int),
        final(infos).instance_id() == old(infos).instance_id(),
        final(infos).map() == old(infos).map().union_prefer_right(receipt_values(*src, n)),
    decreases n,
{
    broadcast use vstd::seq::group_seq_axioms;

    if n > 0 {
        append_receipts(src, (n - 1) as nat, dst, infos);
        let tracked receipt = *src.tracked_borrow(n - 1);
        dst.tracked_push(receipt);
        infos.insert(receipt);
        assert(*dst =~= *old(dst) + src.take(n as int));
    } else {
        assert(*dst =~= *old(dst) + src.take(0));
    }
    assert(infos.map() =~= old(infos).map().union_prefer_right(receipt_values(*src, n)));
}

/// Event re-recording race scenario: A and B both read the same slot. A separate
/// FIFO overwrites it after waiting for B. No host completion is needed to enqueue W.
#[allow(dead_code)]
fn ordered_handoff_produce_a(
    producer: &mut CudaStream,
    snapshot: &mut CudaEvent,
    region: &CudaSlice,
    first: &CudaSlice,
    Tracked(instance): Tracked<&TransferInstance>,
    Tracked(region_perm): Tracked<&mut ReadPerm>,
    Tracked(first_tok): Tracked<&mut SlotToken>,
    Tracked(citations): Tracked<&mut SubmittedMap>,
    Tracked(none): Tracked<&Knows>,
) -> (r: Result<(Ghost<TransferEvent>, Tracked<Submitted>), CudaError>)
    requires
        old(producer).well_formed(),
        old(producer).source().id() == instance.id(),
        old(producer).source().node() == region.slot_ref().loc.node,
        old(producer).tail().is_empty(),
        old(snapshot).well_formed(),
        old(snapshot).device() == old(producer).device(),
        old(snapshot).observer() == region.slot_ref().loc.node,
        old(snapshot).infos().instance_id() == instance.id(),
        region.well_formed(),
        first.well_formed(),
        region.kind() == CudaPointerKind::PinnedHost,
        first.kind() == CudaPointerKind::Device(old(producer).device()),
        region.instance_id() == instance.id(),
        first.instance_id() == instance.id(),
        region.slot_ref().sub_len == first.slot_ref().sub_len,
        region.slot_ref().loc.node == first.slot_ref().loc.node,
        region.slot_ref().loc != first.slot_ref().loc,
        old(region_perm).valid_cooperative(instance.id(), region.slot_ref().loc),
        old(region_perm).frontier() == untouched(),
        slot_owned(*old(first_tok), instance.id(), first.slot_ref().loc, untouched()),
        old(citations).instance_id() == instance.id(),
        old(citations).map() == IMap::<TransferEvent, EventInfo<TransferDomain>>::empty(),
        none.instance_id() == instance.id(),
    ensures
        final(citations).map() == old(citations).map(),
        final(citations).instance_id() == old(citations).instance_id(),
        r matches Ok((a, receipt_a)) ==> {
            let empty = ISet::<TransferEvent>::empty();
            let only_a = empty.insert(a@);
            &&& final(producer).well_formed()
            &&& final(producer).device() == old(producer).device()
            &&& final(producer).source().source() == old(producer).source().source()
            &&& final(producer).source().node() == old(producer).source().node()
            &&& final(producer).source().id() == instance.id()
            &&& final(producer).source().next_seq() == old(producer).source().next_seq() + 1
            &&& a@ == old(producer).source().next_event()
            &&& final(producer).tail() == only_a
            &&& final(producer).infos().map() == IMap::empty().insert(a@, receipt_a@.value())
            &&& receipt_a@.key() == a@
            &&& receipt_a@.instance_id() == instance.id()
            &&& receipt_a@.value().preds == empty
            &&& final(snapshot).well_formed()
            &&& final(snapshot).device() == old(producer).device()
            &&& final(snapshot).observer() == region.slot_ref().loc.node
            &&& final(snapshot).infos().instance_id() == instance.id()
            &&& final(snapshot).recorded() == only_a
            &&& final(snapshot).infos().map() == final(producer).infos().map()
            &&& closure_from(final(snapshot).infos().map(), final(snapshot).recorded()) == only_a
            &&& final(region_perm).advanced_read(*old(region_perm), a@)
        },
{
    let ghost empty = ISet::<TransferEvent>::empty();
    let ghost observer = region.slot_ref().loc.node;
    proof {
        assert(knowledge_of(observer, empty) =~= ISet::empty());
    }
    let (Ghost(a), Tracked(receipt_a)) = memcpy_async(
        producer,
        Tracked(instance),
        first,
        region,
        Tracked(region_perm),
        Tracked(first_tok),
        Tracked(citations),
        Tracked(none),
        Ghost(empty),
    )?;
    event_record(snapshot, producer)?;
    proof {
        assert(receipt_a.value().preds =~= empty);
        assert(closure_from(snapshot.infos().map(), snapshot.recorded()) =~= empty.insert(a));
    }
    Ok((Ghost(a), Tracked(receipt_a)))
}

proof fn lemma_check_handoff_readers(
    tracked region_tok: &SlotToken,
    instance_id: InstanceId,
    loc: SlotLoc,
    a: TransferEvent,
    b: TransferEvent,
)
    requires
        a != b,
        slot_owned(
            *region_tok,
            instance_id,
            loc,
            Frontier { last_writer: None, readers: ISet::empty().insert(a).insert(b) },
        ),
    ensures
        !write_admitted(slot_frontier(*region_tok), ISet::empty().insert(a)),
{
    let only_a = ISet::empty().insert(a);
    assert(slot_frontier(*region_tok).readers.contains(b));
    assert(!only_a.contains(b));
    assert(!write_admitted(slot_frontier(*region_tok), only_a));
}

proof fn lemma_handoff_copy_b_admitted(
    producer: CudaStream,
    region_perm: ReadPerm,
    second_tok: SlotToken,
    citations: SubmittedMap,
    none: Knows,
    instance_id: InstanceId,
    region_loc: SlotLoc,
    second_loc: SlotLoc,
    a: TransferEvent,
    receipt_a_val: EventInfo<TransferDomain>,
)
    requires
        producer.well_formed(),
        producer.source().id() == instance_id,
        producer.tail() == ISet::<TransferEvent>::empty().insert(a),
        producer.infos().map() == IMap::empty().insert(a, receipt_a_val),
        receipt_a_val.preds == ISet::<TransferEvent>::empty(),
        region_perm.valid_cooperative(instance_id, region_loc),
        region_perm.frontier() == (Frontier {
            last_writer: None,
            readers: ISet::empty().insert(a),
        }),
        slot_owned(second_tok, instance_id, second_loc, untouched()),
        citations.instance_id() == instance_id,
        citations.map() == IMap::<TransferEvent, EventInfo<TransferDomain>>::empty(),
        none.instance_id() == instance_id,
    ensures
        copy_admitted(producer, region_perm, second_tok, citations, none, ISet::empty()),
        closure_from(
            producer.infos().map().union_prefer_right(citations.map()),
            producer.tail().union(ISet::empty()),
        ) == ISet::<TransferEvent>::empty().insert(a),
{
    let empty = ISet::<TransferEvent>::empty();
    let only_a = empty.insert(a);
    let merged = producer.infos().map().union_prefer_right(citations.map());
    let waits = producer.tail().union(empty);
    assert(knowledge_of(producer.source().node(), empty) =~= ISet::empty());
    assert(ISet::<(NodeId, TransferEvent)>::empty().subset_of(none.set()));
    assert(merged =~= producer.infos().map());
    assert(waits =~= only_a);
    assert(waits.subset_of(merged.dom())) by {
        assert(merged.dom().contains(a));
    };
    assert(closure_from(merged, waits) =~= only_a) by {
        assert forall|x: TransferEvent|
            #![auto]
            closure_from(merged, waits).contains(x) <==> only_a.contains(x) by {
            if closure_from(merged, waits).contains(x) && !only_a.contains(x) {
                let m = choose|m: TransferEvent|
                    #![auto]
                    waits.contains(m) && merged[m].preds.contains(x);
                assert(m == a);
                assert(merged[a] == receipt_a_val);
            }
        };
    };
    assert(read_admitted(region_perm.frontier(), only_a));
    assert(write_admitted(slot_frontier(second_tok), only_a));
}

#[allow(dead_code)]
fn ordered_handoff_copy_b(
    producer: &mut CudaStream,
    region: &CudaSlice,
    second: &CudaSlice,
    Tracked(instance): Tracked<&TransferInstance>,
    Tracked(region_perm): Tracked<ReadPerm>,
    Tracked(second_tok): Tracked<SlotToken>,
    Tracked(citations): Tracked<&mut SubmittedMap>,
    Tracked(none): Tracked<&Knows>,
    Ghost(a): Ghost<TransferEvent>,
    Ghost(receipt_a_val): Ghost<EventInfo<TransferDomain>>,
) -> (r: Result<
    (Ghost<TransferEvent>, Tracked<Submitted>, Tracked<ReadPerm>, Tracked<SlotToken>),
    CudaError,
>)
    requires
        old(producer).well_formed(),
        old(producer).source().id() == instance.id(),
        old(producer).source().node() == region.slot_ref().loc.node,
        old(producer).source().next_event() != a,
        old(producer).tail() == ISet::<TransferEvent>::empty().insert(a),
        old(producer).infos().map() == IMap::empty().insert(a, receipt_a_val),
        receipt_a_val.preds == ISet::<TransferEvent>::empty(),
        region.well_formed(),
        second.well_formed(),
        region.kind() == CudaPointerKind::PinnedHost,
        second.kind() == CudaPointerKind::Device(old(producer).device()),
        region.instance_id() == instance.id(),
        second.instance_id() == instance.id(),
        region.slot_ref().sub_len == second.slot_ref().sub_len,
        region.slot_ref().loc.node == second.slot_ref().loc.node,
        region.slot_ref().loc != second.slot_ref().loc,
        region_perm is Owned,
        region_perm.valid_cooperative(instance.id(), region.slot_ref().loc),
        region_perm.frontier() == (Frontier {
            last_writer: None,
            readers: ISet::empty().insert(a),
        }),
        slot_owned(second_tok, instance.id(), second.slot_ref().loc, untouched()),
        old(citations).instance_id() == instance.id(),
        old(citations).map() == IMap::<TransferEvent, EventInfo<TransferDomain>>::empty(),
        none.instance_id() == instance.id(),
    ensures
        final(citations).map() == old(citations).map(),
        final(citations).instance_id() == old(citations).instance_id(),
        r matches Ok((b, receipt_b, region_perm_out, second_tok_out)) ==> {
            let only_a = ISet::<TransferEvent>::empty().insert(a);
            &&& b@ != a
            &&& final(producer).well_formed()
            &&& final(producer).device() == old(producer).device()
            &&& final(producer).source().node() == old(producer).source().node()
            &&& final(producer).source().id() == instance.id()
            &&& final(producer).tail() == ISet::<TransferEvent>::empty().insert(b@)
            &&& final(producer).infos().map() == IMap::empty().insert(b@, receipt_b@.value())
            &&& receipt_b@.key() == b@
            &&& receipt_b@.instance_id() == instance.id()
            &&& receipt_b@.value().preds == only_a
            &&& region_perm_out@.advanced_read(region_perm, b@)
            &&& slot_owned(
                second_tok_out@,
                instance.id(),
                second.slot_ref().loc,
                Frontier { last_writer: Some(b@), readers: ISet::empty() },
            )
        },
{
    let ghost empty = ISet::<TransferEvent>::empty();
    let tracked mut region_perm_mut = region_perm;
    let tracked mut second_tok_mut = second_tok;
    proof {
        lemma_handoff_copy_b_admitted(
            *producer,
            region_perm_mut,
            second_tok_mut,
            *citations,
            *none,
            instance.id(),
            region.slot_ref().loc,
            second.slot_ref().loc,
            a,
            receipt_a_val,
        );
    }
    let (Ghost(b), Tracked(receipt_b)) = memcpy_async(
        producer,
        Tracked(instance),
        second,
        region,
        Tracked(&mut region_perm_mut),
        Tracked(&mut second_tok_mut),
        Tracked(citations),
        Tracked(none),
        Ghost(empty),
    )?;
    Ok((Ghost(b), Tracked(receipt_b), Tracked(region_perm_mut), Tracked(second_tok_mut)))
}

#[allow(dead_code)]
fn ordered_handoff_produce_b(
    producer: &mut CudaStream,
    handoff: &mut CudaEvent,
    region: &CudaSlice,
    second: &CudaSlice,
    Tracked(instance): Tracked<&TransferInstance>,
    Tracked(region_perm): Tracked<ReadPerm>,
    Tracked(second_tok): Tracked<SlotToken>,
    Tracked(citations): Tracked<&mut SubmittedMap>,
    Tracked(none): Tracked<&Knows>,
    Ghost(a): Ghost<TransferEvent>,
    Ghost(receipt_a_val): Ghost<EventInfo<TransferDomain>>,
) -> (r: Result<(Ghost<TransferEvent>, Tracked<ReadPerm>, Tracked<SlotToken>), CudaError>)
    requires
        old(producer).well_formed(),
        old(producer).source().id() == instance.id(),
        old(producer).source().node() == region.slot_ref().loc.node,
        old(producer).source().next_event() != a,
        old(producer).tail() == ISet::<TransferEvent>::empty().insert(a),
        old(producer).infos().map() == IMap::empty().insert(a, receipt_a_val),
        receipt_a_val.preds == ISet::<TransferEvent>::empty(),
        old(handoff).well_formed(),
        old(handoff).device() == old(producer).device(),
        old(handoff).observer() == region.slot_ref().loc.node,
        old(handoff).infos().instance_id() == instance.id(),
        region.well_formed(),
        second.well_formed(),
        region.kind() == CudaPointerKind::PinnedHost,
        second.kind() == CudaPointerKind::Device(old(producer).device()),
        region.instance_id() == instance.id(),
        second.instance_id() == instance.id(),
        region.slot_ref().sub_len == second.slot_ref().sub_len,
        region.slot_ref().loc.node == second.slot_ref().loc.node,
        region.slot_ref().loc != second.slot_ref().loc,
        region_perm is Owned,
        region_perm.valid_cooperative(instance.id(), region.slot_ref().loc),
        region_perm.frontier() == (Frontier {
            last_writer: None,
            readers: ISet::empty().insert(a),
        }),
        slot_owned(second_tok, instance.id(), second.slot_ref().loc, untouched()),
        old(citations).instance_id() == instance.id(),
        old(citations).map() == IMap::<TransferEvent, EventInfo<TransferDomain>>::empty(),
        none.instance_id() == instance.id(),
    ensures
        final(citations).map() == old(citations).map(),
        final(citations).instance_id() == old(citations).instance_id(),
        r matches Ok((b, second_perm, region_tok)) ==> {
            let only_a = ISet::<TransferEvent>::empty().insert(a);
            &&& b@ != a
            &&& final(handoff).well_formed()
            &&& final(handoff).device() == old(producer).device()
            &&& final(handoff).observer() == region.slot_ref().loc.node
            &&& final(handoff).infos().instance_id() == instance.id()
            &&& final(handoff).recorded() == ISet::<TransferEvent>::empty().insert(b@)
            &&& final(handoff).infos().map().contains_key(b@)
            &&& final(handoff).infos().map()[b@].preds == only_a
            &&& second_perm@.valid_cooperative(instance.id(), second.slot_ref().loc)
            &&& second_perm@.frontier() == (Frontier {
                last_writer: Some(b@),
                readers: ISet::empty(),
            })
            &&& slot_owned(
                region_tok@,
                instance.id(),
                region.slot_ref().loc,
                Frontier { last_writer: None, readers: only_a.insert(b@) },
            )
        },
{
    let ghost only_a = ISet::<TransferEvent>::empty().insert(a);
    let (Ghost(b), Tracked(_receipt_b), Tracked(region_perm_out), Tracked(second_tok_out)) =
        ordered_handoff_copy_b(
        producer,
        region,
        second,
        Tracked(instance),
        Tracked(region_perm),
        Tracked(second_tok),
        Tracked(citations),
        Tracked(none),
        Ghost(a),
        Ghost(receipt_a_val),
    )?;
    let tracked region_tok = region_perm_out.into_owned();
    let tracked second_perm = ReadPerm::Owned(second_tok_out);
    proof {
        lemma_check_handoff_readers(&region_tok, instance.id(), region.slot_ref().loc, a, b);
    }
    event_record(handoff, producer)?;
    proof {
        assert(handoff.infos().map()[b].preds =~= only_a);
    }
    Ok((Ghost(b), Tracked(second_perm), Tracked(region_tok)))
}

#[allow(dead_code)]
fn ordered_handoff_and_rerecord(
    producer: &mut CudaStream,
    consumer: &mut CudaStream,
    snapshot: &mut CudaEvent,
    handoff: &mut CudaEvent,
    region: &CudaSlice,
    first: &CudaSlice,
    second: &CudaSlice,
    Tracked(instance): Tracked<&TransferInstance>,
    Tracked(region_tok): Tracked<SlotToken>,
    Tracked(first_tok): Tracked<SlotToken>,
    Tracked(second_tok): Tracked<SlotToken>,
) -> Result<(), CudaError>
    requires
        old(producer).well_formed(),
        old(consumer).well_formed(),
        old(producer).source().id() == instance.id(),
        old(consumer).source().id() == instance.id(),
        old(producer).source().node() == region.slot_ref().loc.node,
        old(consumer).source().node() == region.slot_ref().loc.node,
        old(producer).device() == old(consumer).device(),
        old(producer).tail().is_empty(),
        old(consumer).tail().is_empty(),
        old(snapshot).well_formed(),
        old(handoff).well_formed(),
        old(snapshot).device() == old(producer).device(),
        old(handoff).device() == old(producer).device(),
        old(snapshot).observer() == region.slot_ref().loc.node,
        old(handoff).observer() == region.slot_ref().loc.node,
        old(snapshot).infos().instance_id() == instance.id(),
        old(handoff).infos().instance_id() == instance.id(),
        region.well_formed(),
        first.well_formed(),
        second.well_formed(),
        region.kind() == CudaPointerKind::PinnedHost,
        first.kind() == CudaPointerKind::Device(old(producer).device()),
        second.kind() == CudaPointerKind::Device(old(producer).device()),
        region.instance_id() == instance.id(),
        first.instance_id() == instance.id(),
        second.instance_id() == instance.id(),
        region.slot_ref().sub_len == first.slot_ref().sub_len,
        region.slot_ref().sub_len == second.slot_ref().sub_len,
        region.slot_ref().loc.node == first.slot_ref().loc.node,
        region.slot_ref().loc.node == second.slot_ref().loc.node,
        region.slot_ref().loc != first.slot_ref().loc,
        region.slot_ref().loc != second.slot_ref().loc,
        slot_owned(region_tok, instance.id(), region.slot_ref().loc, untouched()),
        slot_owned(first_tok, instance.id(), first.slot_ref().loc, untouched()),
        slot_owned(second_tok, instance.id(), second.slot_ref().loc, untouched()),
{
    let ghost empty = ISet::<TransferEvent>::empty();
    let ghost observer = region.slot_ref().loc.node;
    let tracked none = Knows::empty(instance.id());
    let tracked mut citations = SubmittedMap::empty(instance.id());
    let tracked mut region_perm = ReadPerm::Owned(region_tok);
    let tracked mut first_tok = first_tok;
    let tracked mut second_tok = second_tok;
    proof {
        assert(knowledge_of(observer, empty) =~= ISet::empty());
    }
    let (Ghost(a), Tracked(receipt_a)) = ordered_handoff_produce_a(
        producer,
        snapshot,
        region,
        first,
        Tracked(instance),
        Tracked(&mut region_perm),
        Tracked(&mut first_tok),
        Tracked(&mut citations),
        Tracked(&none),
    )?;
    let (Ghost(b), Tracked(second_perm), Tracked(region_tok)) = ordered_handoff_produce_b(
        producer,
        handoff,
        region,
        second,
        Tracked(instance),
        Tracked(region_perm),
        Tracked(second_tok),
        Tracked(&mut citations),
        Tracked(&none),
        Ghost(a),
        Ghost(receipt_a.value()),
    )?;
    ordered_handoff_consume(
        consumer,
        snapshot,
        handoff,
        region,
        second,
        Tracked(instance),
        Tracked(second_perm),
        Tracked(region_tok),
        Tracked(citations),
        Tracked(none),
        Ghost(a),
        Ghost(b),
    )
}

#[allow(dead_code)]
fn ordered_handoff_consume(
    consumer: &mut CudaStream,
    snapshot: &mut CudaEvent,
    handoff: &CudaEvent,
    region: &CudaSlice,
    second: &CudaSlice,
    Tracked(instance): Tracked<&TransferInstance>,
    Tracked(second_perm): Tracked<ReadPerm>,
    Tracked(region_tok): Tracked<SlotToken>,
    Tracked(citations): Tracked<SubmittedMap>,
    Tracked(none): Tracked<Knows>,
    Ghost(a): Ghost<TransferEvent>,
    Ghost(b): Ghost<TransferEvent>,
) -> Result<(), CudaError>
    requires
        old(consumer).well_formed(),
        old(consumer).source().id() == instance.id(),
        old(consumer).source().node() == region.slot_ref().loc.node,
        old(consumer).device() == handoff.device(),
        old(consumer).tail().is_empty(),
        old(snapshot).well_formed(),
        handoff.well_formed(),
        old(snapshot).device() == old(consumer).device(),
        old(snapshot).observer() == region.slot_ref().loc.node,
        handoff.observer() == region.slot_ref().loc.node,
        old(snapshot).infos().instance_id() == instance.id(),
        handoff.infos().instance_id() == instance.id(),
        region.well_formed(),
        second.well_formed(),
        region.kind() == CudaPointerKind::PinnedHost,
        second.kind() == CudaPointerKind::Device(old(consumer).device()),
        region.instance_id() == instance.id(),
        second.instance_id() == instance.id(),
        region.slot_ref().sub_len == second.slot_ref().sub_len,
        region.slot_ref().loc.node == second.slot_ref().loc.node,
        region.slot_ref().loc != second.slot_ref().loc,
        citations.instance_id() == instance.id(),
        citations.map() == IMap::<TransferEvent, EventInfo<TransferDomain>>::empty(),
        none.instance_id() == instance.id(),
        a != b,
        handoff.recorded() == ISet::<TransferEvent>::empty().insert(b),
        handoff.infos().map().contains_key(b),
        handoff.infos().map()[b].preds == ISet::<TransferEvent>::empty().insert(a),
        old(snapshot).recorded() == ISet::<TransferEvent>::empty().insert(a),
        closure_from(old(snapshot).infos().map(), old(snapshot).recorded()) == ISet::<
            TransferEvent,
        >::empty().insert(a),
        second_perm.valid_cooperative(instance.id(), second.slot_ref().loc),
        second_perm.frontier() == (Frontier { last_writer: Some(b), readers: ISet::empty() }),
        slot_owned(
            region_tok,
            instance.id(),
            region.slot_ref().loc,
            Frontier { last_writer: None, readers: ISet::empty().insert(a).insert(b) },
        ),
{
    let tracked mut second_perm = second_perm;
    let tracked mut region_tok = region_tok;
    let tracked mut citations = citations;
    let ghost empty = ISet::<TransferEvent>::empty();
    let ghost observer = region.slot_ref().loc.node;
    let ghost only_a = empty.insert(a);
    stream_wait_event(consumer, handoff)?;
    proof {
        assert(consumer.tail() =~= empty.insert(b));
        assert(consumer.infos().map()[b].preds.contains(a));
        assert(closure_from(consumer.infos().map(), consumer.tail()) =~= only_a.insert(b));
        let merged = consumer.infos().map().union_prefer_right(citations.map());
        assert(merged =~= consumer.infos().map());
        assert(consumer.tail().union(empty) =~= consumer.tail());
    }
    let (Ghost(w), Tracked(receipt_w)) = memcpy_async(
        consumer,
        Tracked(instance),
        region,
        second,
        Tracked(&mut second_perm),
        Tracked(&mut region_tok),
        Tracked(&mut citations),
        Tracked(&none),
        Ghost(empty),
    )?;
    proof {
        assert(receipt_w.value().preds.contains(b));
    }
    if let EventStatus::Ready(knowledge) = event_query(snapshot, Tracked(instance))? {
        let Tracked(known) = knowledge;
        proof {
            assert(closure_from(snapshot.infos().map(), snapshot.recorded()) =~= only_a);
            assert(known.set() == knowledge_of(observer, only_a));
            assert(!known.set().contains((observer, b)));
        }
        event_record(snapshot, consumer)?;
        proof {
            assert(snapshot.recorded() == empty.insert(w));
            assert(known.set() == knowledge_of(observer, only_a));
            assert(!known.set().contains((observer, b)));
        }
    }
    Ok(())
}

} // verus!
