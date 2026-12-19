//! Synchronized waits only: one service stream and one willingness bit per
//! warp poll. Other work frames this projection. This does not constrain
//! staggered or divergent executions, or establish byte protection.
use super::*;
use credit::history::generation::progress;
use progress::observation::{self as obs, Action, Cursor};

pub mod registers;

verus! {

/// Only a retry returns to the label. A release has an After, but no
/// further waiting cut. Service never changes the selected warp.
pub open spec fn step(d: Projection, c: Cut, act: Action) -> Option<Cut> {
    match act {
        Action::Other => Some(c),
        Action::Service(f) => {
            if credit::enabled(reached(d, c.history)->Some_0, f) {
                Some(convergence::paid(c, c.history.push(Step::Complete(f))))
            } else {
                None
            }
        },
        Action::Test(t) => {
            let bit = t && complete(d, c.history);
            match attempt(d, c, Seq::new(32, |_: int| bit)) {
                Some(r) if r.outcome is Retry => Some(Cut { live: r.live, ..c }),
                _ => None,
            }
        },
    }
}

pub open spec fn before(d: Projection, w: Cut, a: spec_fn(nat) -> Action, i: nat) -> Option<Cut>
    decreases i,
{
    if i == 0 {
        Some(w)
    } else if let Some(c) = before(d, w, a, (i - 1) as nat) {
        step(d, c, a((i - 1) as nat))
    } else {
        None
    }
}

pub open spec fn tests(a: spec_fn(nat) -> Action, i: nat) -> nat
    decreases i,
{
    if i == 0 {
        0
    } else {
        let j = (i - 1) as nat;
        tests(a, j) + if a(j) is Test {
            1nat
        } else {
            0nat
        }
    }
}

pub open spec fn preserved(w: Cut, c: Cut, count: nat) -> bool {
    let g = w.warp;
    let z = w.live;
    let y = c.live;
    let t = z.xs[g];
    let u = y.xs[g];
    &&& c.cta == w.cta && c.warp == g
    &&& y.views == z.views && y.seen == z.seen && y.xs.len() == z.xs.len()
    &&& forall|h: int| 0 <= h < z.xs.len() && h != g ==> #[trigger] y.xs[h] == z.xs[h]
    &&& u.visits == t.visits && u.group.round == t.group.round + 3 * count
    &&& u.group.warp.ideals == t.group.warp.ideals && u.group.warp.traces == t.group.warp.traces
}

proof fn position(d: Projection, c: Cut)
    requires
        c.ready(d),
        c.index == c.history.len(),
    ensures
        obs::positioned(d, c.visit(0)),
        0 <= c.warp < c.live.xs.len(),
        reached(d, c.history) is Some,
        funded(d, c.history),
{
    hide(reached);
    hide(funded);
    hide(Visit::waiting);
    assert(c.history.take(c.index) =~= c.history);
}

proof fn uniform(bit: bool)
    ensures
        ({
            let reports = Seq::new(32, |_: int| bit);
            &&& reports.contains(true) == bit
            &&& reports.contains(false) == !bit
            &&& bit ==> reports == convergence::yes()
        }),
{
    let reports = Seq::new(32, |_: int| bit);
    assert(reports.len() == 32);
    assert(reports[0] == bit);
    assert(reports.contains(bit));
    if reports.contains(!bit) {
        let i = choose|i: int| 0 <= i < reports.len() && #[trigger] reports[i] == !bit;
        assert(reports[i] == bit);
    }
    if bit {
        assert(reports =~= convergence::yes());
    }
}

/// Includes a stale response on a fully paid object. In that case the
/// negative physical try still writes every predicate and uses three rounds.
pub proof fn lemma_test(d: Projection, c: Cut, t: bool) -> (r: After)
    requires
        c.ready(d),
        c.index == c.history.len(),
    ensures
        ({
            let bit = t && complete(d, c.history);
            let ts = r.live.xs[c.warp].group.warp.threads;
            let next = Cut { live: r.live, ..c };
            let act = Action::Test(t);
            let v = c.visit(0);
            let cursor = obs::advance(d, obs::start_wait(v), act);
            &&& attempt(d, c, Seq::new(32, |_: int| bit)) == Some(r)
            &&& framed(c, r.live)
            &&& forall|lane: int| 0 <= lane < 32 ==> executed(d, c, lane, bit, #[trigger] ts[lane])
            &&& if bit {
                &&& r.outcome is Release && step(d, c, act) is None
                &&& attempt(d, c, convergence::yes()) == Some(r)
                &&& r.ledger.phase == reuse::at(d, 1).initial && credit::outstanding(r.ledger.loads)
                    == 0
                &&& cursor == Some(Cursor { visit: v, exit: Some((r.ledger.phase, ts[0])) })
            } else {
                &&& r.outcome is Retry && step(d, c, act) == Some(next)
                &&& r.ledger == reached(d, c.history)->Some_0 && next.ready(d)
                &&& cursor == Some(obs::start_wait(next.visit(0)))
            }
        }),
{
    hide(Cut::ready);
    hide(attempt);
    hide(complete);
    hide(reached);
    hide(funded);
    hide(phase::poll);
    hide(phase::waiting_for);
    hide(try_wait);
    hide(spec_step);
    hide(spec_state_well_formed);
    hide(Visit::waiting);
    hide(reuse::linked);
    hide(credit::outstanding);
    hide(obs::fresh);
    hide(dispatch::coherent);
    hide(eligible);
    let v = c.visit(0);
    position(d, c);
    obs::lemma_signals(d, v);
    let bit = t && complete(d, c.history);
    let reports = Seq::new(32, |_: int| bit);
    uniform(bit);
    lemma_attempt(d, c, reports);
    let r = attempt(d, c, reports)->Some_0;
    let s = r.live.xs[c.warp].group.warp.threads[0];
    assert(executed(d, c, 0, bit, s));
    assert(c.history.take(c.index) =~= c.history);
    if bit {
        assert(c.test(d, 0, bit) == Some((r.ledger.phase, s))) by {
            reveal(reuse::linked);
        }
    } else {
        let next = Cut { live: r.live, ..c };
        assert(s.pc == v.pre.pc);
        assert(next.visit(0) == (Visit { pre: s, ..v }));
    }
    r
}

proof fn service(d: Projection, c: Cut, f: credit::Fragment)
    requires
        c.ready(d),
        c.index == c.history.len(),
        credit::enabled(reached(d, c.history)->Some_0, f),
    ensures
        ({
            let next = convergence::paid(c, c.history.push(Step::Complete(f)));
            &&& next.ready(d)
            &&& obs::advance(d, obs::start_wait(c.visit(0)), Action::Service(f)) == Some(
                obs::start_wait(next.visit(0)),
            )
        }),
{
    hide(funded);
    hide(reached);
    hide(credit::enabled);
    hide(credit::service);
    hide(credit::outstanding);
    hide(complete);
    hide(dispatch::coherent);
    hide(eligible);
    hide(spec_state_well_formed);
    hide(wait_layout);
    hide(resolve_target);
    hide(resolve_parity);
    position(d, c);
    progress::lemma_advance(d, c.history, reached(d, c.history)->Some_0, f);
    let h = c.history.push(Step::Complete(f));
    let next = convergence::paid(c, h);
    assert(h.take(h.len() as int) =~= h);
    assert forall|lane: int| 0 <= lane < 32 implies (#[trigger] next.visit(lane)).waiting(d) by {
        assert(c.visit(lane).waiting(d));
    }
}

proof fn advance(d: Projection, w: Cut, c: Cut, k: nat, act: Action)
    requires
        c.ready(d),
        c.index == c.history.len(),
        preserved(w, c, k),
        obs::permitted(d, obs::start_wait(c.visit(0)), act),
    ensures
        ({
            let cursor = obs::advance(d, obs::start_wait(c.visit(0)), act);
            &&& cursor is Some
            &&& match step(d, c, act) {
                Some(next) => {
                    &&& cursor == Some(obs::start_wait(next.visit(0)))
                    &&& next.ready(d) && next.index == next.history.len()
                    &&& preserved(
                        w,
                        next,
                        k + if act is Test {
                            1nat
                        } else {
                            0nat
                        },
                    )
                },
                None => cursor->Some_0.exit is Some && act == Action::Test(true) && complete(
                    d,
                    c.history,
                ),
            }
        }),
{
    hide(Cut::ready);
    hide(attempt);
    hide(executed);
    hide(complete);
    hide(reached);
    hide(credit::enabled);
    hide(credit::outstanding);
    hide(dispatch::coherent);
    hide(eligible);
    hide(obs::advance);
    match act {
        Action::Other => {
            position(d, c);
            reveal(obs::advance);
        },
        Action::Service(f) => service(d, c, f),
        Action::Test(t) => {
            let r = lemma_test(d, c, t);
            if !(t && complete(d, c.history)) {
                assert forall|h: int|
                    0 <= h < w.live.xs.len() && h != w.warp implies #[trigger] r.live.xs[h]
                    == w.live.xs[h] by {
                    assert(c.live.xs[h] == w.live.xs[h]);
                }
            }
        },
    }
}

/// Simulate even unfair prefixes. The observer freezes on exit; the
/// physical loop instead ceases to supply cuts there and forever after.
proof fn prefix(d: Projection, w: Cut, a: spec_fn(nat) -> Action, i: nat)
    requires
        w.ready(d),
        w.index == w.history.len(),
        obs::legal(d, w.visit(0), a),
    ensures
        ({
            let run = obs::run(d, w.visit(0), a, i);
            &&& run is Some
            &&& match before(d, w, a, i) {
                Some(c) => {
                    &&& run == Some(obs::start_wait(c.visit(0)))
                    &&& c.ready(d) && c.index == c.history.len()
                    &&& preserved(w, c, tests(a, i))
                },
                None => run->Some_0.exit is Some,
            }
        }),
    decreases i,
{
    hide(Cut::ready);
    hide(Cut::visit);
    hide(preserved);
    hide(obs::advance);
    hide(obs::permitted);
    hide(complete);
    hide(step);
    if i == 0 {
        reveal(preserved);
    } else {
        let j = (i - 1) as nat;
        prefix(d, w, a, j);
        if let Some(c) = before(d, w, a, j) {
            advance(d, w, c, tests(a, j), a(j));
        } else {
            reveal(obs::advance);
        }
    }
}

proof fn first_exit(d: Projection, v: Visit, a: spec_fn(nat) -> Action, i: nat) -> (n: nat)
    requires
        obs::positioned(d, v),
        obs::legal(d, v, a),
        obs::run(d, v, a, i) matches Some(x) && x.exit is Some,
    ensures
        obs::run(d, v, a, n) matches Some(x) && x.exit is None,
        obs::run(d, v, a, n + 1) matches Some(x) && x.exit is Some,
    decreases i,
{
    hide(obs::advance);
    hide(obs::follows);
    hide(obs::positioned);
    hide(obs::legal);
    assert(i > 0);
    let j = (i - 1) as nat;
    let x = obs::lemma_prefix_safe(d, v, a, j, j);
    if x.exit is Some {
        first_exit(d, v, a, j)
    } else {
        j
    }
}

/// The returned cut is immediately before the first successful try, not
/// the initial live state with a completed history substituted into it.
pub proof fn lemma_replay(d: Projection, w: Cut, a: spec_fn(nat) -> Action) -> (out: (
    nat,
    Cut,
    After,
))
    requires
        w.ready(d),
        w.index == w.history.len(),
        obs::legal(d, w.visit(0), a),
        obs::fair(d, w.visit(0), a),
    ensures
        ({
            let (n, c, r) = out;
            let ts = r.live.xs[c.warp].group.warp.threads;
            &&& a(n) == Action::Test(true) && before(d, w, a, n) == Some(c)
            &&& c.ready(d) && c.index == c.history.len() && complete(d, c.history)
            &&& preserved(w, c, tests(a, n))
            &&& w.history.len() <= c.history.len() && c.history.take(w.history.len() as int)
                == w.history
            &&& forall|j: int|
                w.history.len() <= j < c.history.len() ==> #[trigger] c.history[j] is Complete
            &&& forall|i: nat|
                i < n ==> (#[trigger] before(d, w, a, i) matches Some(p) && {
                    &&& p.ready(d) && p.index == p.history.len() && preserved(w, p, tests(a, i))
                    &&& step(d, p, a(i)) is Some
                    &&& a(i) == Action::Test(true) ==> !complete(d, p.history)
                })
            &&& forall|i: nat| n < i ==> #[trigger] before(d, w, a, i) is None
            &&& attempt(d, c, convergence::yes()) == Some(r) && r.outcome is Release
            &&& framed(c, r.live) && r.ledger.phase == reuse::at(d, 1).initial
            &&& credit::outstanding(r.ledger.loads) == 0
            &&& forall|lane: int| 0 <= lane < 32 ==> executed(d, c, lane, true, #[trigger] ts[lane])
        }),
{
    hide(Cut::ready);
    hide(preserved);
    hide(obs::fair);
    hide(obs::positioned);
    hide(obs::advance);
    hide(obs::permitted);
    hide(step);
    hide(attempt);
    hide(executed);
    hide(complete);
    hide(framed);
    hide(credit::outstanding);
    hide(reuse::linked);
    let v = w.visit(0);
    position(d, w);
    let end = obs::lemma_resume(d, v, a, 0);
    let n = first_exit(d, v, a, end);
    prefix(d, w, a, n);
    let c = before(d, w, a, n)->Some_0;
    let x = obs::lemma_prefix_safe(d, v, a, n, n);
    assert(x.visit.history == c.history);
    advance(d, w, c, tests(a, n), a(n));
    assert(step(d, c, a(n)) is None);
    assert forall|i: nat| i < n implies #[trigger] before(d, w, a, i) matches Some(p) && {
        &&& p.ready(d) && p.index == p.history.len() && preserved(w, p, tests(a, i))
        &&& step(d, p, a(i)) is Some
        &&& a(i) == Action::Test(true) ==> !complete(d, p.history)
    } by {
        obs::lemma_prefix_safe(d, v, a, i, n);
        obs::lemma_prefix_safe(d, v, a, i + 1, n);
        prefix(d, w, a, i);
        let p = before(d, w, a, i)->Some_0;
        advance(d, w, p, tests(a, i), a(i));
        if a(i) == Action::Test(true) {
            lemma_test(d, p, true);
        }
    }
    assert forall|i: nat| n < i implies #[trigger] before(d, w, a, i) is None by {
        obs::lemma_prefix_safe(d, v, a, n + 1, i);
        prefix(d, w, a, i);
    }
    let r = lemma_test(d, c, true);
    (n, c, r)
}

} // verus!
