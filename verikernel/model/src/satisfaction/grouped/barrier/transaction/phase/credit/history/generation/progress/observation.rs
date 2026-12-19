//! The service and lowered wait projection after all loads and arrivals.
//! A test can miss even on a paid generation. An unrelated dispatch must
//! frame the waiting thread and this object; it supplies no liveness.
use super::*;

pub mod controls;

verus! {

pub ghost enum Action {
    Other,
    Service(Fragment),
    Test(bool),
}

/// A positive attempt freezes the exact cut before resumption. A negative
/// one changes the predicate register at the actual backedge.
pub ghost struct Cursor {
    pub visit: Visit,
    pub exit: Option<(Phase, ThreadState)>,
}

pub open spec fn start_wait(v: Visit) -> Cursor {
    Cursor { visit: v, exit: None }
}

pub open spec fn fresh(g: Projection, v: Visit) -> bool {
    let x = reached(g, v.history)->Some_0;
    parity_passes(x.phase, resolve_parity(v.pre, v.parity)->Some_0)
}

/// The boolean is the environment's willingness to report a visible
/// change. Even a fresh read cannot manufacture a change of parity.
pub open spec fn advance(g: Projection, c: Cursor, a: Action) -> Option<Cursor> {
    let v = c.visit;
    if c.exit is Some {
        Some(c)
    } else if let Some(x) = reached(g, v.history) {
        match a {
            Action::Other => Some(c),
            Action::Service(f) => match service(x, f) {
                Some(_) => Some(
                    start_wait(Visit { history: v.history.push(Step::Complete(f)), ..v }),
                ),
                None => None,
            },
            Action::Test(current) => {
                let bit = current && fresh(g, v);
                match poll(&g.launch, g.placement, g.lines, v.ctx, v.pre, x.phase, bit) {
                    Some(result) if bit => Some(Cursor { exit: Some(result), ..c }),
                    Some((_, post)) => Some(start_wait(Visit { pre: post, ..v })),
                    None => None,
                }
            },
        }
    } else {
        None
    }
}

pub open spec fn positioned(g: Projection, v: Visit) -> bool {
    v.waiting(g) && funded(g, v.history) && reached(g, v.history) is Some
}

pub open spec fn follows(g: Projection, first: Visit, c: Cursor) -> bool {
    let v = c.visit;
    let n = first.history.len();
    &&& positioned(g, v)
    &&& v == (Visit { history: v.history, pre: v.pre, ..first })
    &&& n <= v.history.len() && v.history.take(n as int) == first.history
    &&& forall|i: int| n <= i < v.history.len() ==> #[trigger] v.history[i] is Complete
    &&& v.pre == first.pre || v.pre == spec_set_p(first.pre, first.pred.id, false)
    &&& if let Some((b, t)) = c.exit {
        &&& reuse::linked(g, v, b)
        &&& t == spec_with_pc(spec_set_p(first.pre, first.pred.id, true), first.pre.pc + 3)
    } else {
        true
    }
}

pub open spec fn rank(g: Projection, c: Cursor) -> nat {
    if c.exit is Some {
        0
    } else {
        1 + outstanding(reached(g, c.visit.history)->Some_0.loads)
    }
}

pub open spec fn permitted(g: Projection, c: Cursor, a: Action) -> bool {
    c.exit is None && a is Service ==> enabled(reached(g, c.visit.history)->Some_0, a->Service_0)
}

pub proof fn lemma_signals(g: Projection, v: Visit)
    requires
        positioned(g, v),
    ensures
        fresh(g, v) == complete(g, v.history),
        fresh(g, v) == (rank(g, start_wait(v)) == 1),
        fresh(g, v) || exists|f: Fragment| #[trigger] enabled(reached(g, v.history)->Some_0, f),
{
    hide(replay);
    hide(paid);
    hide(source);
    hide(enabled);
    hide(suffix);
    let h = v.history;
    assert(h.take(h.len() as int) =~= h);
    let x = lemma_prefix(g, h, h.len() as int);
    if !complete(g, h) {
        let f = lemma_offer(g, h, x);
        assert(enabled(x, f));
    }
    assert(x.phase.generation == g.initial.generation + 1 <==> complete(g, h));
}

proof fn lemma_retest(g: Projection, v: Visit, first: Visit, current: bool) -> (d: Cursor)
    requires
        follows(g, first, start_wait(v)),
    ensures
        advance(g, start_wait(v), Action::Test(current)) == Some(d),
        follows(g, first, d),
        d.exit is Some <==> current && fresh(g, v),
        d.visit.history == v.history,
{
    hide(replay);
    hide(suffix);
    hide(source);
    hide(paid);
    hide(poll);
    hide(wait_layout);
    hide(spec_step);
    hide(spec_state_well_formed);
    let h = v.history;
    assert(h.take(h.len() as int) =~= h);
    let x = reuse::lemma_wait(g, v, h.len() as int);
    lemma_signals(g, v);
    let pred = v.pred.id;
    let reported = current && fresh(g, v);
    let post = spec_set_p(v.pre, pred, reported);
    assert(post.p =~= first.pre.p.update(pred as int, Some(reported)));
    assert(post == spec_set_p(first.pre, first.pred.id, reported));
    if reported {
        let b = reuse::at(g, 1).initial;
        assert(reuse::linked(g, v, b));
        Cursor { visit: v, exit: Some((b, spec_with_pc(post, post.pc + 3))) }
    } else {
        lemma_retry(
            &g.launch,
            g.placement,
            g.lines,
            v.ctx,
            v.pre,
            false,
            v.target,
            v.parity,
            v.pred,
        );
        assert(spec_state_well_formed(post));
        let w = Visit { pre: post, ..v };
        assert(w.waiting(g));
        start_wait(w)
    }
}

/// This is safety for *every* allowed action. In particular no fairness or
/// successful outcome is needed to rule out a fault on the next attempt.
pub proof fn lemma_advance_cursor(g: Projection, first: Visit, c: Cursor, a: Action) -> (d: Cursor)
    requires
        follows(g, first, c),
        permitted(g, c, a),
    ensures
        advance(g, c, a) == Some(d),
        follows(g, first, d),
        rank(g, d) <= rank(g, c),
        c.exit is Some ==> d == c,
        c.exit is None && (a is Service || (a == Action::Test(true) && rank(g, c) == 1)) ==> rank(
            g,
            d,
        ) < rank(g, c),
{
    hide(replay);
    hide(suffix);
    hide(service);
    hide(enabled);
    hide(poll);
    hide(Visit::waiting);
    if c.exit is Some {
        c
    } else {
        let v = c.visit;
        match a {
            Action::Other => c,
            Action::Test(current) => {
                lemma_signals(g, v);
                lemma_retest(g, v, first, current)
            },
            Action::Service(f) => {
                let h = v.history;
                let x = reached(g, h)->Some_0;
                lemma_advance(g, h, x, f);
                let end = h.push(Step::Complete(f));
                let w = Visit { history: end, ..v };
                assert(w.waiting(g)) by {
                    reveal(Visit::waiting);
                }
                assert(end.take(first.history.len() as int) =~= h.take(first.history.len() as int));
                assert forall|i: int|
                    first.history.len() <= i < end.len() implies #[trigger] end[i] is Complete by {
                    if i < h.len() {
                        assert(end[i] == h[i]);
                    }
                }
                start_wait(w)
            },
        }
    }
}

pub open spec fn run(g: Projection, v: Visit, a: spec_fn(nat) -> Action, i: nat) -> Option<Cursor>
    decreases i,
{
    if i == 0 {
        Some(start_wait(v))
    } else if let Some(c) = run(g, v, a, (i - 1) as nat) {
        advance(g, c, a((i - 1) as nat))
    } else {
        None
    }
}

pub open spec fn legal(g: Projection, v: Visit, a: spec_fn(nat) -> Action) -> bool {
    forall|i: nat| #[trigger] run(g, v, a, i) matches Some(c) ==> permitted(g, c, a(i))
}

pub open spec fn justice(g: Projection, c: Cursor, a: spec_fn(nat) -> Action, i: nat) -> bool {
    let x = reached(g, c.visit.history)->Some_0;
    c.exit is None ==> {
        &&& (exists|f: Fragment| #[trigger] enabled(x, f)) ==> exists|j: nat|
            j >= i && #[trigger] a(j) is Service
        &&& fresh(g, c.visit) ==> exists|j: nat| j >= i && #[trigger] a(j) == Action::Test(true)
    }
}

/// Justice for two distinct services. This does not require a specific
/// fragment, an observed phase, a successful branch or a bound on retries.
pub open spec fn fair(g: Projection, v: Visit, a: spec_fn(nat) -> Action) -> bool {
    forall|i: nat| #[trigger] run(g, v, a, i) matches Some(c) ==> justice(g, c, a, i)
}

pub proof fn lemma_prefix_safe(
    g: Projection,
    v: Visit,
    a: spec_fn(nat) -> Action,
    i: nat,
    j: nat,
) -> (c: Cursor)
    requires
        positioned(g, v),
        legal(g, v, a),
        i <= j,
    ensures
        run(g, v, a, j) == Some(c),
        follows(g, v, c),
        run(g, v, a, i) matches Some(b) && rank(g, c) <= rank(g, b) && (b.exit is Some ==> b == c),
    decreases j,
{
    hide(advance);
    hide(replay);
    hide(Visit::waiting);
    hide(suffix);
    if j == 0 {
        assert(v.history.take(v.history.len() as int) =~= v.history);
        start_wait(v)
    } else {
        let k = (j - 1) as nat;
        let b = lemma_prefix_safe(
            g,
            v,
            a,
            if i < j {
                i
            } else {
                k
            },
            k,
        );
        lemma_advance_cursor(g, v, b, a(k))
    }
}

/// A fair stream must reach the actual positive attempt. The completed
/// history and the post-branch thread come from the very same run.
pub proof fn lemma_resume(g: Projection, v: Visit, a: spec_fn(nat) -> Action, now: nat) -> (i: nat)
    requires
        positioned(g, v),
        legal(g, v, a),
        fair(g, v, a),
    ensures
        now <= i,
        run(g, v, a, i) matches Some(c) && c.exit is Some && follows(g, v, c),
    decreases rank(g, run(g, v, a, now)->Some_0),
{
    hide(run);
    hide(advance);
    hide(positioned);
    hide(enabled);
    hide(replay);
    let c = lemma_prefix_safe(g, v, a, now, now);
    if c.exit is Some {
        now
    } else {
        lemma_signals(g, c.visit);
        let j = if rank(g, c) == 1 {
            choose|j: nat| j >= now && #[trigger] a(j) == Action::Test(true)
        } else {
            choose|j: nat| j >= now && #[trigger] a(j) is Service
        };
        let b = lemma_prefix_safe(g, v, a, now, j);
        let d = lemma_advance_cursor(g, v, b, a(j));
        assert(run(g, v, a, j + 1) == Some(d)) by {
            reveal(run);
        }
        lemma_resume(g, v, a, j + 1)
    }
}

} // verus!
