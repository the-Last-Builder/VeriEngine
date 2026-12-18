//! Projection of the reached steps on one placed barrier, starting without
//! any issued copies. The enclosing execution must supply the actual thread
//! snapshots, their continuity, and every step on this object. This checks
//! both ends of each instruction; it does not schedule threads or prove
//! permission, movement of data, publication, or eventual service.
use super::*;

pub mod generation;

verus! {

pub ghost enum Step {
    Load(ThreadContext, ThreadState, ThreadState),
    Arrive(ThreadState, ThreadState),
    Complete(Fragment),
}

pub open spec fn replay(
    op: &OpSpec,
    inp: &InputState,
    l: &CoreLaunch,
    b: Binding,
    p: Placement,
    lines: Seq<FlatPtxLine>,
    initial: Phase,
    h: Seq<Step>,
) -> Option<Ledger>
    decreases h.len(),
{
    if h.len() == 0 {
        if valid(initial) {
            Some(Ledger { phase: initial, loads: Seq::empty() })
        } else {
            None
        }
    } else if let Some(x) = replay(op, inp, l, b, p, lines, initial, h.drop_last()) {
        match h.last() {
            Step::Load(ctx, s, post) => match issue_load(op, inp, l, b, p, lines, ctx, s, x) {
                Some((y, t)) if t == post => Some(y),
                _ => None,
            },
            Step::Arrive(s, post) => match issue::issue(l, p, lines, s, Some(x.phase)) {
                Some(a) if a.post == post => Some(Ledger { phase: a.phase, ..x }),
                _ => None,
            },
            Step::Complete(f) => service(x, f),
        }
    } else {
        None
    }
}

/// Independently count all fragments at this occurrence, including any
/// multiplicity. Equality with the union's cardinality rules out overlap.
pub open spec fn paid(h: Seq<Step>, i: nat) -> (Set<int>, nat)
    decreases h.len(),
{
    if h.len() == 0 {
        (Set::empty(), 0)
    } else {
        let (bytes, count) = paid(h.drop_last(), i);
        match h.last() {
            Step::Complete(f) if f.ticket.ordinal == i => (
                bytes.union(f.bytes),
                count + f.bytes.len(),
            ),
            _ => (bytes, count),
        }
    }
}

pub open spec fn source(
    op: &OpSpec,
    inp: &InputState,
    l: &CoreLaunch,
    b: Binding,
    p: Placement,
    lines: Seq<FlatPtxLine>,
    initial: Phase,
    h: Seq<Step>,
    j: int,
    load: Load,
) -> bool {
    &&& 0 <= j < h.len()
    &&& match (h[j], replay(op, inp, l, b, p, lines, initial, h.take(j))) {
        (Step::Load(ctx, s, post), Some(x)) => {
            &&& load.ticket == (Ticket {
                issuer: ctx.coords,
                ordinal: x.loads.len(),
                address: x.phase.address,
                generation: x.phase.generation,
            })
            &&& load.pc == s.pc && post == spec_with_pc(s, s.pc + 1)
            &&& tile::request(op, inp, l, b, p, lines, ctx, s) == Some(load.request)
            &&& load.request.barrier == Some(x.phase.address)
            &&& s.pc < lines.len() && lines[s.pc as int] is Inst
                && lines[s.pc as int]->Inst_inst is TmaLoadG2S
        },
        _ => false,
    }
}

/// Recover the actual fetched operation and the exact partition of its
/// bytes for *any* accepted prefix. No caller-supplied set of prior services.
pub proof fn lemma_receipt(
    op: &OpSpec,
    inp: &InputState,
    l: &CoreLaunch,
    b: Binding,
    p: Placement,
    lines: Seq<FlatPtxLine>,
    initial: Phase,
    h: Seq<Step>,
    y: Ledger,
    i: nat,
) -> (j: int)
    requires
        replay(op, inp, l, b, p, lines, initial, h) == Some(y),
    ensures
        if i < y.loads.len() {
            let load = y.loads[i as int];
            let (bytes, count) = paid(h, i);
            &&& load.ticket.ordinal == i
            &&& source(op, inp, l, b, p, lines, initial, h, j, load)
            &&& bytes.disjoint(load.due) && bytes.union(load.due) == set_int_range(
                0,
                load.request.bytes(),
            )
            &&& bytes.len() == count && count + load.due.len() == load.request.bytes()
            &&& load.due.len() == 0 ==> bytes == set_int_range(0, load.request.bytes()) && forall|
                f: Fragment,
            |
                f.ticket == load.ticket ==> !(#[trigger] enabled(y, f))
        } else {
            paid(h, i) == (Set::<int>::empty(), 0nat)
        },
    decreases h.len(),
{
    hide(tile::request);
    hide(issue::issue);
    hide(change);
    hide(Request::supported);
    if h.len() == 0 {
        return 0;
    }
    let pre = h.drop_last();
    let x = replay(op, inp, l, b, p, lines, initial, pre)->Some_0;
    let j = lemma_receipt(op, inp, l, b, p, lines, initial, pre, x, i);
    let k = i as int;
    let load = y.loads[k];
    let old = x.loads[k];
    let (seen, count) = paid(pre, i);
    let (bytes, total) = paid(h, i);
    match h.last() {
        Step::Load(ctx, s, post) => {
            lemma_issue_load(op, inp, l, b, p, lines, ctx, s, x, y, post);
            if i == x.loads.len() {
                let last = h.len() - 1;
                assert(h.take(last) =~= pre);
                assert(source(op, inp, l, b, p, lines, initial, h, last, load));
                assert(bytes.union(load.due) =~= load.due);
                return last;
            }
        },
        Step::Complete(f) => {
            assert(enabled(x, f));
            if f.ticket.ordinal == i {
                assert(f.bytes.subset_of(old.due));
                assert(seen.disjoint(f.bytes));
                lemma_set_disjoint_lens(seen, f.bytes);
                assert(load.due.disjoint(f.bytes));
                assert(load.due.union(f.bytes) =~= old.due);
                lemma_set_disjoint_lens(load.due, f.bytes);
                assert(bytes.union(load.due) =~= seen.union(old.due));
                assert(bytes.disjoint(load.due));
            }
        },
        Step::Arrive(_, _) => {},
    }
    if i < y.loads.len() {
        assert(i < x.loads.len());
        assert(h[j] == pre[j]);
        assert(h.take(j) =~= pre.take(j));
        assert(source(op, inp, l, b, p, lines, initial, h, j, load));
        if load.due.len() == 0 {
            load.due.lemma_len0_is_empty();
            assert(bytes.union(load.due) =~= bytes);
            assert forall|f: Fragment| f.ticket == load.ticket implies !(#[trigger] enabled(
                y,
                f,
            )) by {
                if enabled(y, f) {
                    assert(f.bytes.contains(f.bytes.choose()));
                }
            }
        }
    }
    j
}

/// Compose local eligibility with provenance and global accounting. The
/// prefix need not end in a successful service or even have a continuation.
pub proof fn lemma_live(
    op: &OpSpec,
    inp: &InputState,
    l: &CoreLaunch,
    b: Binding,
    p: Placement,
    lines: Seq<FlatPtxLine>,
    initial: Phase,
    h: Seq<Step>,
    x: Ledger,
    r: Outside,
    f: Fragment,
) -> (y: Ledger)
    requires
        replay(op, inp, l, b, p, lines, initial, h) == Some(x),
        accounted(x, r),
        enabled(x, f),
    ensures
        service(x, f) == Some(y),
        preserved(x.phase, y, r),
        replay(op, inp, l, b, p, lines, initial, h.push(Step::Complete(f))) == Some(y),
        ({
            let i = f.ticket.ordinal;
            let load = x.loads[i as int];
            let done = paid(h, i);
            &&& exists|j: int| #[trigger] source(op, inp, l, b, p, lines, initial, h, j, load)
            &&& done.0.disjoint(f.bytes)
            &&& done.1 + f.bytes.len() + y.loads[i as int].due.len() == load.request.bytes()
            &&& paid(h.push(Step::Complete(f)), i).1 == done.1 + f.bytes.len()
        }),
{
    hide(tile::request);
    hide(issue::issue);
    hide(issue_load);
    hide(service);
    let i = f.ticket.ordinal;
    let j = lemma_receipt(op, inp, l, b, p, lines, initial, h, x, i);
    assert(source(op, inp, l, b, p, lines, initial, h, j, x.loads[i as int]));
    assert(paid(h, i).0.disjoint(f.bytes));
    let y = lemma_service(x, r, f);
    assert(h.push(Step::Complete(f)).drop_last() =~= h);
    y
}

} // verus!
