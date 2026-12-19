//! A failed poll writes a predicate and branches back to the label.
use super::*;

verus! {

/// Every waiting prefix retains the lane's PC, data registers, memory and
/// scalar ordinal. No fairness or eventual release is needed.
pub proof fn lemma_retained(d: Projection, w: Cut, a: spec_fn(nat) -> Action, n: nat, c: Cut)
    requires
        w.ready(d),
        w.index == w.history.len(),
        obs::legal(d, w.visit(0), a),
        before(d, w, a, n) == Some(c),
    ensures
        c.warp == w.warp,
        forall|j: int|
            0 <= j < 32 ==> {
                let s = w.live.xs[w.warp].group.warp.threads[j];
                let t = #[trigger] c.live.xs[c.warp].group.warp.threads[j];
                t == ThreadState { p: t.p, ..s }
            },
    decreases n,
{
    hide(Cut::ready);
    hide(obs::legal);
    hide(preserved);
    hide(attempt);
    hide(executed);
    hide(framed);
    hide(complete);
    hide(reached);
    hide(credit::enabled);
    hide(obs::advance);
    if n > 0 {
        let i = (n - 1) as nat;
        let prev = before(d, w, a, i)->Some_0;
        assert(step(d, prev, a(i)) == Some(c));
        lemma_retained(d, w, a, i, prev);
        match a(i) {
            Action::Other => {},
            Action::Service(_) => {},
            Action::Test(t) => {
                prefix(d, w, a, i);
                let r = lemma_test(d, prev, t);
                assert(!(t && complete(d, prev.history)));
                assert(c == (Cut { live: r.live, ..prev }));
                let pre = prev.live.xs[prev.warp].group.warp.threads;
                let post = r.live.xs[prev.warp].group.warp.threads;
                assert forall|j: int| 0 <= j < 32 implies #[trigger] post[j] == (ThreadState {
                    p: post[j].p,
                    ..pre[j]
                }) by {
                    assert(executed(d, prev, j, false, post[j]));
                    reveal(executed);
                }
            },
        }
    }
}

} // verus!
