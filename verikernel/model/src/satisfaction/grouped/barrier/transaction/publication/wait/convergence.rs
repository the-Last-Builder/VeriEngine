//! The service component of a schedule is shared by the entire warp. Tests
//! may be staggered, stale or interleaved with unrelated work. At the join
//! compare *registers* to a positive warp attempt, not timestamps, round
//! counters or event histories. Reaching this cut does not publish memory.
use super::*;
use credit::history::generation::progress;
use progress::observation::{self as obs, Action, Cursor};

verus! {

/// A common time axis only for fragment delivery. After any lane has exited
/// further payment cannot be enabled; its frozen state cannot lose a byte.
pub open spec fn common(a: spec_fn(nat) -> Action, b: spec_fn(nat) -> Action) -> bool {
    forall|i: nat| #[trigger] a(i) is Service || #[trigger] b(i) is Service ==> a(i) == b(i)
}

pub open spec fn admissible(d: Projection, w: Cut, actions: Seq<spec_fn(nat) -> Action>) -> bool {
    &&& w.ready(d) && w.index == w.history.len() && actions.len() == 32
    &&& forall|lane: int|
        0 <= lane < 32 ==> {
            let a = #[trigger] actions[lane];
            &&& common(actions[0], a)
            &&& obs::legal(d, w.visit(lane), a)
        }
}

pub open spec fn fair(d: Projection, w: Cut, actions: Seq<spec_fn(nat) -> Action>) -> bool {
    forall|lane: int| 0 <= lane < 32 ==> #[trigger] obs::fair(d, w.visit(lane), actions[lane])
}

proof fn lemma_history(d: Projection, v: Visit, c: Cursor, a: Action) -> (next: Cursor)
    requires
        obs::follows(d, v, c),
        obs::permitted(d, c, a),
    ensures
        obs::advance(d, c, a) == Some(next),
        ({
            let h = c.visit.history;
            next.visit.history == if a is Service && !complete(d, h) {
                h.push(Step::Complete(a->Service_0))
            } else {
                h
            }
        }),
{
    hide(credit::history::replay);
    hide(credit::enabled);
    hide(suffix);
    hide(phase::poll);
    hide(credit::service);
    hide(Visit::waiting);
    let next = obs::lemma_advance_cursor(d, v, c, a);
    let h = c.visit.history;
    if let Action::Service(f) = a {
        if c.exit is None {
            progress::lemma_advance(d, h, reached(d, h)->Some_0, f);
        } else {
            assert(complete(d, h));
        }
    }
    next
}

/// No justice premise. Two lanes which start on the same visit cannot
/// end up with different tickets, even while only one of them has exited.
pub proof fn lemma_same_prefix(
    d: Projection,
    u: Visit,
    v: Visit,
    a: spec_fn(nat) -> Action,
    b: spec_fn(nat) -> Action,
    i: nat,
)
    requires
        obs::positioned(d, u) && obs::positioned(d, v) && u.history == v.history,
        obs::legal(d, u, a) && obs::legal(d, v, b) && common(a, b),
    ensures
        obs::run(d, u, a, i) is Some && obs::run(d, v, b, i) is Some,
        obs::run(d, u, a, i)->Some_0.visit.history == obs::run(d, v, b, i)->Some_0.visit.history,
    decreases i,
{
    hide(obs::advance);
    hide(obs::follows);
    hide(obs::positioned);
    hide(complete);
    if i > 0 {
        let j = (i - 1) as nat;
        lemma_same_prefix(d, u, v, a, b, j);
        let x = obs::lemma_prefix_safe(d, u, a, j, j);
        let y = obs::lemma_prefix_safe(d, v, b, j, j);
        assert(x.visit.history == y.visit.history);
        let s = lemma_history(d, u, x, a(j));
        let t = lemma_history(d, v, y, b(j));
        assert(s.visit.history == t.visit.history);
    }
}

proof fn lemma_position(d: Projection, w: Cut, lane: int)
    requires
        w.ready(d) && w.index == w.history.len(),
        0 <= lane < 32,
    ensures
        obs::positioned(d, w.visit(lane)),
        w.visit(lane).history == w.history,
{
    hide(funded);
    hide(reached);
    hide(Visit::waiting);
    assert(w.history.take(w.index) =~= w.history);
}

// Take the maximum of *derived* witness times. No bound or simultaneous
// successful vote from the implementation is a premise.
proof fn lemma_all(d: Projection, w: Cut, actions: Seq<spec_fn(nat) -> Action>, n: int) -> (i: nat)
    requires
        admissible(d, w, actions) && fair(d, w, actions),
        0 <= n <= 32,
    ensures
        forall|lane: int|
            0 <= lane < n ==> (#[trigger] obs::run(d, w.visit(lane), actions[lane], i) matches Some(
                c,
            ) && c.exit is Some),
    decreases n,
{
    hide(Cut::ready);
    hide(Cut::visit);
    hide(obs::run);
    hide(obs::legal);
    hide(obs::fair);
    hide(obs::positioned);
    if n == 0 {
        0
    } else {
        let k = n - 1;
        let j = lemma_all(d, w, actions, k);
        lemma_position(d, w, k);
        let i = obs::lemma_resume(d, w.visit(k), actions[k], j);
        assert forall|lane: int| 0 <= lane < n implies #[trigger] obs::run(
            d,
            w.visit(lane),
            actions[lane],
            i,
        ) matches Some(c) && c.exit is Some by {
            if lane < k {
                lemma_position(d, w, lane);
                obs::lemma_prefix_safe(d, w.visit(lane), actions[lane], j, i);
            }
        }
        i
    }
}

pub open spec fn paid(w: Cut, h: Seq<Step>) -> Cut {
    Cut { history: h, index: h.len() as int, ..w }
}

pub open spec fn yes() -> Seq<bool> {
    Seq::new(32, |_: int| true)
}

/// Each actual exit is linked to the same next generation, with no pending
/// tickets. A synchronized positive attempt projects the same lane values.
pub proof fn lemma_converge(d: Projection, w: Cut, actions: Seq<spec_fn(nat) -> Action>) -> (out: (
    nat,
    Seq<Step>,
))
    requires
        admissible(d, w, actions) && fair(d, w, actions),
    ensures
        ({
            let (i, h) = out;
            let cut = paid(w, h);
            let release = attempt(d, cut, yes())->Some_0;
            &&& complete(d, h) && h.take(w.history.len() as int) == w.history
            &&& cut.ready(d) && attempt(d, cut, yes()) == Some(release)
            &&& release.outcome is Release && release.ledger.phase == reuse::at(d, 1).initial
            &&& credit::outstanding(release.ledger.loads) == 0
            &&& forall|lane: int|
                0 <= lane < 32 ==> (#[trigger] obs::run(
                    d,
                    w.visit(lane),
                    actions[lane],
                    i,
                ) matches Some(c) && {
                    let s = release.live.xs[w.warp].group.warp.threads[lane];
                    &&& c.visit.history == h && c.exit == Some((release.ledger.phase, s))
                    &&& reuse::linked(d, c.visit, release.ledger.phase)
                })
        }),
{
    hide(obs::run);
    hide(obs::legal);
    hide(obs::fair);
    hide(attempt);
    hide(Visit::waiting);
    hide(dispatch::coherent);
    hide(fixed);
    hide(credit::outstanding);
    hide(credit::history::replay);
    hide(phase::poll);
    hide(spec_step);
    hide(try_wait);
    hide(complete);
    hide(funded);
    let i = lemma_all(d, w, actions, 32);
    let v = w.visit(0);
    lemma_position(d, w, 0);
    let first = obs::lemma_prefix_safe(d, v, actions[0], i, i);
    let h = first.visit.history;
    assert(first.exit is Some);
    assert(complete(d, h));
    let cut = paid(w, h);
    assert(h.take(h.len() as int) =~= h);
    assert forall|lane: int| 0 <= lane < 32 implies (#[trigger] cut.visit(lane)).waiting(d) by {
        assert(w.visit(lane).waiting(d));
        reveal(Visit::waiting);
    }
    assert(cut.ready(d));
    assert(yes()[0] && yes().contains(true) && !yes().contains(false));
    lemma_attempt(d, cut, yes());
    let release = attempt(d, cut, yes())->Some_0;
    assert forall|lane: int| 0 <= lane < 32 implies #[trigger] obs::run(
        d,
        w.visit(lane),
        actions[lane],
        i,
    ) matches Some(c) && {
        let s = release.live.xs[w.warp].group.warp.threads[lane];
        &&& c.visit.history == h && c.exit == Some((release.ledger.phase, s))
        &&& reuse::linked(d, c.visit, release.ledger.phase)
    } by {
        let u = w.visit(lane);
        lemma_position(d, w, lane);
        lemma_same_prefix(d, v, u, actions[0], actions[lane], i);
        let c = obs::lemma_prefix_safe(d, u, actions[lane], i, i);
        assert(c.exit is Some);
        let s = release.live.xs[w.warp].group.warp.threads[lane];
        assert(executed(d, cut, lane, true, s));
        assert(c.exit->Some_0.1 == s);
    }
    (i, h)
}

} // verus!
