//! An inductive obligation for every prefix, not an order selected to make
//! the barrier finish. A transfer may discharge its bytes in positive pieces.
//! Attribution of each piece to a real outstanding copy is a service premise.
use super::*;

verus! {

/// Arrivals still to execute, bytes still to expect, and bytes still to
/// complete. Even a zero-byte arrival is a separate required participant.
pub ghost struct Remaining {
    pub arrivals: nat,
    pub expect: nat,
    pub credit: nat,
}

pub open spec fn possible(r: Remaining) -> bool {
    &&& r.arrivals <= 1048575 && r.expect <= 1048575 && r.credit <= 1048575
    &&& r.arrivals == 0 ==> r.expect == 0
}

pub open spec fn empty(r: Remaining) -> bool {
    r.arrivals == 0 && r.expect == 0 && r.credit == 0
}

pub open spec fn pending(b: Phase, r: Remaining) -> bool {
    &&& valid(b) && b.observed && possible(r)
    &&& b.pending == r.arrivals
    &&& b.debt == r.credit - r.expect
}

/// Choose any outstanding arrival, or any nonempty part of a credit.
/// No ordering premise between expectation and completion is necessary.
pub open spec fn consumes(r: Remaining, d: Change, t: Remaining) -> bool {
    &&& possible(t)
    &&& match d {
        Change::Arrive(n) => r.arrivals == t.arrivals + 1 && r.expect == t.expect + n && r.credit
            == t.credit,
        Change::Complete(n) => r.arrivals == t.arrivals && r.expect == t.expect && n > 0 && r.credit
            == t.credit + n,
    }
}

pub proof fn lemma_prefix(b: Phase, r: Remaining, d: Change, t: Remaining) -> (out: Phase)
    requires
        pending(b, r),
        consumes(r, d, t),
    ensures
        change(b, d) == Some(out),
        valid(out),
        out.address == b.address && out.expected == b.expected,
        t.arrivals + t.credit < r.arrivals + r.credit,
        if empty(t) {
            &&& out.generation == b.generation + 1
            &&& out.pending == b.expected && out.debt == 0 && !out.observed
        } else {
            &&& out.generation == b.generation
            &&& pending(out, t)
        },
{
    assert(in_range(t.credit - t.expect));
    assert(empty(t) <==> t.arrivals == 0 && t.credit == t.expect);
    assert(change(b, d) is Some);
    let out = change(b, d)->Some_0;
    lemma_change(b, d, out);
    out
}

/// A closed phase consumes all arrivals and credits from a fresh generation.
/// This relation permits an arbitrary phase number, not just the first use.
pub open spec fn balanced(b: Phase, r: Remaining) -> bool {
    &&& valid(b) && b.observed && b.pending == b.expected && b.debt == 0
    &&& possible(r) && r.arrivals == b.expected && r.credit == r.expect
}

pub open spec fn schedule(r: Remaining, steps: Seq<Change>) -> bool
    decreases steps.len(),
{
    if steps.len() == 0 {
        empty(r)
    } else {
        exists|t: Remaining| #[trigger] consumes(r, steps[0], t) && schedule(t, steps.drop_first())
    }
}

pub open spec fn execute(b: Phase, steps: Seq<Change>) -> Option<Phase>
    decreases steps.len(),
{
    if steps.len() == 0 {
        Some(b)
    } else {
        match change(b, steps[0]) {
            Some(next) => execute(next, steps.drop_first()),
            None => None,
        }
    }
}

/// The phase cannot advance at any proper prefix. Finite completion follows
/// when the outstanding work is served; this does not assume a fair device.
pub proof fn lemma_schedule(b: Phase, r: Remaining, steps: Seq<Change>) -> (out: Phase)
    requires
        pending(b, r),
        schedule(r, steps),
    ensures
        steps.len() > 0,
        execute(b, steps) == Some(out),
        out == (Phase {
            generation: b.generation + 1,
            pending: b.expected,
            debt: 0,
            observed: false,
            ..b
        }),
        forall|i: int|
            0 <= i < steps.len() ==> {
                let pre = #[trigger] execute(b, steps.take(i));
                &&& pre is Some && pre->Some_0.generation == b.generation
                &&& valid(pre->Some_0)
            },
    decreases steps.len(),
{
    assert(!empty(r));
    assert(steps.len() > 0);
    let rest = steps.drop_first();
    let t = choose|t: Remaining| #[trigger] consumes(r, steps[0], t) && schedule(t, rest);
    let next = lemma_prefix(b, r, steps[0], t);
    let out = if empty(t) {
        if rest.len() > 0 {
            let u = choose|u: Remaining| #[trigger]
                consumes(t, rest[0], u) && schedule(u, rest.drop_first());
            assert(false);
        }
        next
    } else {
        lemma_schedule(next, t, rest)
    };
    assert forall|i: int| 0 <= i < steps.len() implies {
        let pre = #[trigger] execute(b, steps.take(i));
        &&& pre is Some && pre->Some_0.generation == b.generation
        &&& valid(pre->Some_0)
    } by {
        if i > 0 {
            assert(steps.take(i)[0] == steps[0]);
            assert(steps.take(i).drop_first() =~= rest.take(i - 1));
            assert(execute(next, rest.take(i - 1)) is Some);
        }
    }
    out
}

/// At equal parity, one more credited byte is not extra evidence. It makes
/// the signed debt negative and the phase does not retire on its arrival.
proof fn excess_credit(a: int) {
    let b = start(a, 1);
    let credited = change(b, Change::Complete(17))->Some_0;
    assert(change(b, Change::Complete(17)) is Some && credited.debt == -17);
    let end = change(credited, Change::Arrive(16));
    assert(end is Some && end->Some_0.pending == 0 && end->Some_0.debt == -1
        && end->Some_0.generation == 0);
}

proof fn split_completion(a: int) {
    let b = start(a, 2);
    let r = Remaining { arrivals: 2, expect: 32, credit: 32 };
    let t = Remaining { credit: 16, ..r };
    let u = Remaining { arrivals: 1, expect: 0, ..t };
    let v = Remaining { credit: 0, ..u };
    let zero = Remaining { arrivals: 0, ..v };
    let s = lemma_prefix(b, r, Change::Complete(16), t);
    let s = lemma_prefix(s, t, Change::Arrive(32), u);
    let s = lemma_prefix(s, u, Change::Complete(16), v);
    assert(s.generation == 0 && s.pending == 1 && s.debt == 0);
    let end = lemma_prefix(s, v, Change::Arrive(0), zero);
    assert(end.generation == 1 && end.pending == 2 && !end.observed);
}

} // verus!
