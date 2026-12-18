//! Deliver one real ticket, then stagger the first fresh observation by
//! lane. A stale vote is a physical retry, not a second byte service.
use super::*;
use credit::history::generation::progress;
use progress::observation::{self as obs, Action};

verus! {

spec fn stream(f: Fragment, lane: int) -> (spec_fn(nat) -> Action) {
    |i: nat|
        if i == 0 {
            Action::Service(f)
        } else {
            Action::Test(i > lane)
        }
}

proof fn scheduled(d: Projection, v: Visit, f: Fragment, lane: int)
    requires
        obs::positioned(d, v),
        credit::enabled(reached(d, v.history)->Some_0, f),
        complete(d, v.history.push(Step::Complete(f))),
        0 <= lane < 32,
    ensures
        obs::legal(d, v, stream(f, lane)) && obs::fair(d, v, stream(f, lane)),
        obs::run(d, v, stream(f, lane), 2) matches Some(c) && {
            &&& c.visit.history == v.history.push(Step::Complete(f))
            &&& c.exit is Some <==> lane == 0
        },
{
    hide(obs::run);
    hide(obs::advance);
    hide(credit::history::replay);
    hide(credit::enabled);
    hide(credit::service);
    hide(phase::poll);
    hide(complete);
    hide(suffix);
    let a = stream(f, lane);
    let h = v.history.push(Step::Complete(f));
    assert(obs::run(d, v, a, 0) == Some(obs::start_wait(v))) by {
        reveal(obs::run);
    }
    assert forall|i: nat| #[trigger] obs::run(d, v, a, i) is Some implies obs::permitted(
        d,
        obs::run(d, v, a, i)->Some_0,
        a(i),
    ) by {}
    let first = obs::lemma_prefix_safe(d, v, a, 0, 1);
    assert(first.visit.history == h && first.exit is None) by {
        reveal(obs::run);
        reveal(obs::advance);
    }
    assert(first.visit.waiting(d));
    assert(h.take(h.len() as int) =~= h);
    reuse::lemma_wait(d, first.visit, h.len() as int);
    assert(obs::fresh(d, first.visit));
    let second = obs::lemma_prefix_safe(d, v, a, 1, 2);
    assert(second.visit.history == h && (second.exit is Some <==> lane == 0)) by {
        reveal(obs::run);
        reveal(obs::advance);
    }
    assert forall|i: nat| #[trigger]
        obs::run(d, v, a, i) is Some && obs::run(d, v, a, i)->Some_0.exit is None implies {
        let c = obs::run(d, v, a, i)->Some_0;
        let y = reached(d, c.visit.history)->Some_0;
        &&& (exists|t: Fragment| #[trigger] credit::enabled(y, t)) ==> exists|j: nat|
            j >= i && #[trigger] a(j) is Service
        &&& obs::fresh(d, c.visit) ==> exists|j: nat|
            j >= i && #[trigger] a(j) == Action::Test(true)
    } by {
        let c = obs::run(d, v, a, i)->Some_0;
        assert(a(i + 32) == Action::Test(true));
        if i == 0 {
            assert(a(0) is Service);
        } else {
            obs::lemma_prefix_safe(d, v, a, 1, i);
            lemma_close(d, h);
            assert(obs::rank(d, first) == 1);
            let y = reached(d, c.visit.history)->Some_0;
            if exists|t: Fragment| #[trigger] credit::enabled(y, t) {
                let t = choose|t: Fragment| credit::enabled(y, t);
                progress::lemma_advance(d, c.visit.history, y, t);
                assert(false);
            }
        }
    }
}

pub(crate) proof fn handoff(d: Projection, w: Cut, f: Fragment)
    requires
        w.ready(d),
        w.index == w.history.len(),
        credit::enabled(reached(d, w.history)->Some_0, f),
        complete(d, w.history.push(Step::Complete(f))),
    ensures
        ({
            let paid = convergence::paid(w, w.history.push(Step::Complete(f)));
            &&& paid.ready(d) && attempt(d, paid, convergence::yes()) is Some
        }),
{
    hide(obs::legal);
    hide(obs::fair);
    hide(obs::run);
    hide(Visit::waiting);
    hide(reached);
    hide(funded);
    hide(complete);
    hide(credit::enabled);
    let actions = Seq::new(32, |lane: int| stream(f, lane));
    assert(w.history.take(w.index) =~= w.history);
    assert forall|lane: int| 0 <= lane < 32 implies {
        let a = #[trigger] actions[lane];
        &&& convergence::common(actions[0], a)
        &&& obs::legal(d, w.visit(lane), a) && obs::fair(d, w.visit(lane), a)
    } by {
        scheduled(d, w.visit(lane), f, lane);
    }
    scheduled(d, w.visit(0), f, 0);
    scheduled(d, w.visit(31), f, 31);
    let lead = obs::run(d, w.visit(0), actions[0], 2)->Some_0;
    let lag = obs::run(d, w.visit(31), actions[31], 2)->Some_0;
    assert(lead.exit is Some && lag.exit is None && lead.visit.history == lag.visit.history);
    let skip = |_: nat| Action::Other;
    assert((actions[0])(0) is Service && skip(0) == Action::Other);
    assert(!convergence::common(actions[0], skip));
    let (i, h) = convergence::lemma_converge(d, w, actions);
    obs::lemma_prefix_safe(
        d,
        w.visit(31),
        actions[31],
        if i <= 2 {
            i
        } else {
            2
        },
        if i <= 2 {
            2
        } else {
            i
        },
    );
    assert(i > 2);
    obs::lemma_prefix_safe(d, w.visit(0), actions[0], 2, i);
    assert(h == w.history.push(Step::Complete(f)));
}

} // verus!
