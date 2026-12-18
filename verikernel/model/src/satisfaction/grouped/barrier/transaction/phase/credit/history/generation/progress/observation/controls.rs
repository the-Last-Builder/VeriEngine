//! One byte is still due. Any finite number of unrelated steps is legal.
//! A stale read after payment must branch back even though the phase changed.
use super::*;

verus! {

spec fn sample(f: Fragment, delay: nat) -> (spec_fn(nat) -> Action) {
    |i: nat|
        if i < delay {
            Action::Other
        } else if i == delay {
            Action::Service(f)
        } else {
            Action::Test(i > delay + 1)
        }
}

proof fn before(g: Projection, v: Visit, f: Fragment, delay: nat, i: nat)
    requires
        positioned(g, v),
        i <= delay,
    ensures
        run(g, v, sample(f, delay), i) == Some(start_wait(v)),
    decreases i,
{
    if i > 0 {
        before(g, v, f, delay, (i - 1) as nat);
    }
}

pub proof fn lemma_last_byte(g: Projection, v: Visit, delay: nat)
    requires
        positioned(g, v),
        outstanding(reached(g, v.history)->Some_0.loads) == 1,
{
    hide(run);
    hide(advance);
    hide(service);
    hide(enabled);
    hide(replay);
    hide(poll);
    hide(suffix);
    lemma_signals(g, v);
    let f = lemma_offer(g, v.history, reached(g, v.history)->Some_0);
    let a = sample(f, delay);
    assert forall|i: nat| #[trigger] run(g, v, a, i) is Some implies permitted(
        g,
        run(g, v, a, i)->Some_0,
        a(i),
    ) by {
        if i == delay {
            before(g, v, f, delay, i);
        }
    }
    let paid = lemma_prefix_safe(g, v, a, delay, delay + 1);
    before(g, v, f, delay, delay);
    lemma_prefix_safe(g, v, a, delay, delay);
    assert(paid.exit is None && rank(g, paid) == 1) by {
        lemma_advance_cursor(g, v, start_wait(v), a(delay));
        reveal(run);
        reveal(advance);
    }
    let stale = lemma_prefix_safe(g, v, a, delay + 1, delay + 2);
    assert(stale.exit is None && stale.visit.pre.pc == v.pre.pc && stale.visit.history
        == paid.visit.history) by {
        reveal(run);
        lemma_retest(g, paid.visit, v, false);
    }
    assert forall|i: nat| #[trigger] run(g, v, a, i) is Some implies justice(
        g,
        run(g, v, a, i)->Some_0,
        a,
        i,
    ) by {
        let c = run(g, v, a, i)->Some_0;
        assert(a(i + delay + 2) == Action::Test(true));
        if i <= delay {
            assert(a(delay) is Service);
        } else if c.exit is None {
            lemma_prefix_safe(g, v, a, delay + 1, i);
            lemma_signals(g, c.visit);
            let x = reached(g, c.visit.history)->Some_0;
            if exists|t: Fragment| #[trigger] enabled(x, t) {
                let t = choose|t: Fragment| enabled(x, t);
                lemma_advance(g, c.visit.history, x, t);
                assert(false);
            }
        }
    }
    let j = lemma_resume(g, v, a, 0);
    assert(j > delay + 2) by {
        if j <= delay + 2 {
            lemma_prefix_safe(g, v, a, j, delay + 2);
        }
    }
    let skip = |_: nat| Action::Test(false);
    assert(legal(g, v, skip));
    assert(!fair(g, v, skip)) by {
        assert(run(g, v, skip, 0) == Some(start_wait(v))) by {
            reveal(run);
        }
        assert(exists|t: Fragment| #[trigger] enabled(reached(g, v.history)->Some_0, t));
    }
}

} // verus!
