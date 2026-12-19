//! A single common feed for all lanes, not staggered or divergent replies.
//! Retries advance the physical warp even when no fragment is delivered.
use super::*;
use progress::observation as obs;
use wait::replay as polls;

pub mod launch;
pub mod reader;

verus! {

/// Name the join for the schedule premises. The two produces and dispatch
/// are projections, not assumptions that any transition succeeded.
#[verifier::opaque]
pub open spec fn waiting_cut(g: Projection, pre: Fetch, d: Arm) -> Cut {
    let a = load(pre, d);
    let p = pre.publication;
    let b = p.cta;
    let x = pre.warp;
    let t = pre.lane;
    let first = producer::produce(g, b, a.live, x, t, Seq::empty())->Some_0;
    let next = producer::produce(g, b, first.live, x, t, seq![a.step()])->Some_0;
    Cut {
        cta: b,
        live: dispatch::apply(&g.launch, g.placement, b, p.choices, next.live, x)->Some_0,
        warp: x,
        history: seq![a.step(), step(a)],
        index: 2,
    }
}

pub proof fn lemma_start(g: Projection, pre: Fetch, d: Arm, q: Request) -> (out: (
    Round,
    Round,
    Cut,
))
    requires
        guard(g, pre, d),
        operands(g, pre, d, q),
    ensures
        ({
            let (first, next, w) = out;
            let a = load(pre, d);
            &&& issued(g, pre, d, q, first, next, w) && w == waiting_cut(g, pre, d)
            &&& a.request(g) == Some(q) && w.history.len() == 2
            &&& w.history[0] == a.step() && w.history[1] == step(a)
            &&& w.ready(g) && w.index == w.history.len() && !complete(g, w.history)
            &&& forall|j: int|
                0 <= j < 32 ==> #[trigger] w.test(g, j, true) is None && w.test(g, j, false) is Some
        }),
{
    hide(guard);
    hide(operands);
    hide(dispatch::apply);
    hide(producer::produce);
    hide(Fetch::request);
    hide(Fetch::step);
    hide(load);
    hide(step);
    hide(Cut::ready);
    hide(Cut::test);
    hide(reached);
    hide(complete);
    hide(credit::outstanding);
    reveal(waiting_cut);
    lemma_waiting(g, pre, d, q)
}

/// A retry changes the predicate and the round, not the load's insertion
/// key, epoch or the earlier accesses of this or any other warp.
proof fn carry(a: Fetch, q: Request, w: Cut, c: Cut, count: nat)
    requires
        observation::continuity(a, q, w),
        a.warp == w.warp && a.live.xs.len() == w.live.xs.len(),
        polls::preserved(w, c, count),
    ensures
        observation::continuity(a, q, c),
        c.warp == w.warp && c.live.seen == w.live.seen,
        c.live.xs[w.warp].group.round == w.live.xs[w.warp].group.round + 3 * count,
{
    hide(shared_log::clear);
    hide(halves_log::epoch);
    assert forall|h: int| 0 <= h < a.live.xs.len() implies {
        let x = #[trigger] c.live.xs[h];
        &&& x.visits == a.live.xs[h].visits && x.visits.len() == halves_log::epoch(a)
        &&& a.live.xs[h].group.round <= x.group.round
    } by {
        assert(w.live.xs[h].visits == a.live.xs[h].visits);
        if h != w.warp {
            assert(c.live.xs[h] == w.live.xs[h]);
        }
    }
}

proof fn rounds_at_release(g: Projection, w: Cut, c: Cut, r: wait::After)
    requires
        w.ready(g),
        wait::framed(c, r.live),
    ensures
        w.live.xs.len() == w.cta.warps,
        r.live.seen == c.live.seen,
        r.live.xs[c.warp].group.round == c.live.xs[c.warp].group.round + 3,
{
    hide(dispatch::coherent);
    hide(barrier::fixed);
    hide(reuse::Visit::waiting);
    hide(warp::warp_ready);
    hide(rounds::full);
    hide(funded);
    hide(reached);
}

/// Project the issue without opening any of the later completion steps.
proof fn origin(h: Seq<Step>, prefix: Seq<Step>)
    requires
        0 < prefix.len() <= h.len(),
        h.take(prefix.len() as int) == prefix,
    ensures
        h[0] == prefix[0],
{
    assert(h.take(prefix.len() as int)[0] == h[0]);
}

/// Keep the prefix and all physical lane poststates available together
/// without unfolding them while binding bytes to the reached cut.
#[verifier::opaque]
pub open spec fn first_release(
    g: Projection,
    w: Cut,
    feed: spec_fn(nat) -> obs::Action,
    out: (nat, Cut, wait::After),
) -> bool {
    let (n, c, r) = out;
    let ts = r.live.xs[c.warp].group.warp.threads;
    &&& polls::before(g, w, feed, n) == Some(c) && feed(n) == obs::Action::Test(true)
    &&& forall|i: nat|
        i < n ==> (#[trigger] polls::before(g, w, feed, i) matches Some(p) && {
            &&& polls::step(g, p, feed(i)) is Some
            &&& feed(i) == obs::Action::Test(true) ==> !complete(g, p.history)
        })
    &&& forall|i: nat| n < i ==> #[trigger] polls::before(g, w, feed, i) is None
    &&& w.history.len() <= c.history.len() && c.history.take(w.history.len() as int) == w.history
    &&& forall|j: int|
        w.history.len() <= j < c.history.len() ==> #[trigger] c.history[j] is Complete
    &&& c.ready(g) && c.index == c.history.len() && complete(g, c.history)
    &&& polls::preserved(w, c, polls::tests(feed, n))
    &&& vote::unanimous(g, c) == Some(r) && r.outcome is Release && wait::framed(c, r.live)
    &&& forall|lane: int| 0 <= lane < 32 ==> wait::executed(g, c, lane, true, #[trigger] ts[lane])
}

proof fn release(g: Projection, w: Cut, feed: spec_fn(nat) -> obs::Action) -> (out: (
    nat,
    Cut,
    wait::After,
))
    requires
        w.ready(g) && w.index == w.history.len() && w.history.len() > 0,
        obs::legal(g, w.visit(0), feed),
        obs::fair(g, w.visit(0), feed),
    ensures
        first_release(g, w, feed, out),
        ({
            let (n, c, r) = out;
            &&& c.history.len() > 0 && c.history[0] == w.history[0]
            &&& complete(g, c.history) && vote::paid(g, c)
            &&& polls::preserved(w, c, polls::tests(feed, n))
            &&& polls::tests(feed, n + 1) == polls::tests(feed, n) + 1
            &&& vote::unanimous(g, c) == Some(r) && wait::framed(c, r.live)
        }),
{
    hide(obs::legal);
    hide(obs::fair);
    hide(Cut::visit);
    hide(Cut::ready);
    hide(complete);
    hide(convergence::yes);
    hide(wait::framed);
    hide(reuse::at);
    hide(credit::outstanding);
    hide(polls::before);
    hide(polls::step);
    hide(polls::preserved);
    hide(wait::attempt);
    hide(wait::executed);
    reveal(vote::paid);
    reveal(vote::unanimous);
    reveal(first_release);
    let out = polls::lemma_replay(g, w, feed);
    origin(out.1.history, w.history);
    out
}

/// Every common test consumes three physical rounds, including the
/// successful test after the `count` retries.
#[verifier::opaque]
pub open spec fn timing(pre: Fetch, d: Arm, c: Cut, r: wait::After, count: nat) -> bool {
    let a = load(pre, d);
    let key = halves_log::key(a);
    &&& c.warp == pre.warp && r.live.seen == pre.live.seen
    &&& key == (pre.warp, pre.live.xs[pre.warp].group.round + 1)
    &&& halves_log::epoch(a) == halves_log::epoch(pre)
    &&& c.live.xs[pre.warp].group.round == key.1 + 3 + 3 * count
    &&& r.live.xs[pre.warp].group.round == key.1 + 3 + 3 * (count + 1)
}

/// Relate the release to the source round using only the frames, not a
/// replay of the instruction or service streams.
proof fn connect(
    g: Projection,
    pre: Fetch,
    d: Arm,
    q: Request,
    start: (Round, Round, Cut),
    c: Cut,
    r: wait::After,
    count: nat,
)
    requires
        guard(g, pre, d),
        prior(pre, q),
        issued(g, pre, d, q, start.0, start.1, start.2),
        start.2.ready(g),
        polls::preserved(start.2, c, count),
        wait::framed(c, r.live),
    ensures
        observation::continuity(load(pre, d), q, c),
        timing(pre, d, c, r, count),
{
    hide(guard);
    hide(prior);
    hide(issued);
    hide(load);
    hide(Cut::ready);
    hide(polls::preserved);
    hide(wait::framed);
    hide(halves_log::key);
    hide(halves_log::epoch);
    hide(observation::continuity);
    reveal(timing);
    let w = start.2;
    rounds_at_release(g, w, c, r);
    continuity(g, pre, d, q, start.0, start.1, w, w);
    carry(load(pre, d), q, w, c, count);
}

/// The elected prefix, synchronized release and original insertion slot.
#[verifier::opaque]
pub open spec fn synchronized(
    g: Projection,
    pre: Fetch,
    d: Arm,
    q: Request,
    feed: spec_fn(nat) -> obs::Action,
    start: (Round, Round, Cut),
    end: (nat, Cut, wait::After),
) -> bool {
    let (first, next, w) = start;
    let (n, c, r) = end;
    &&& issued(g, pre, d, q, first, next, w) && w == waiting_cut(g, pre, d)
    &&& w.ready(g) && first_release(g, w, feed, end)
    &&& settled(q, c.history)
    &&& polls::tests(feed, n + 1) == polls::tests(feed, n) + 1
    &&& timing(pre, d, c, r, polls::tests(feed, n))
}

/// The feed determines the cut independently of the lane, binding proof
/// and byte projection used later for publication.
pub proof fn lemma_reach(
    g: Projection,
    pre: Fetch,
    d: Arm,
    q: Request,
    feed: spec_fn(nat) -> obs::Action,
) -> (out: ((Round, Round, Cut), (nat, Cut, wait::After)))
    requires
        guard(g, pre, d),
        operands(g, pre, d, q),
        prior(pre, q),
        obs::legal(g, waiting_cut(g, pre, d).visit(0), feed),
        obs::fair(g, waiting_cut(g, pre, d).visit(0), feed),
    ensures
        synchronized(g, pre, d, q, feed, out.0, out.1),
        ({
            let a = load(pre, d);
            let c = out.1.1;
            &&& a.request(g) == Some(q) && vote::paid(g, c)
            &&& c.history.len() > 0 && c.history[0] == a.step()
            &&& observation::continuity(a, q, c)
        }),
{
    hide(guard);
    hide(operands);
    hide(prior);
    hide(issued);
    hide(load);
    hide(Fetch::request);
    hide(Fetch::step);
    hide(step);
    hide(obs::legal);
    hide(obs::fair);
    hide(Cut::visit);
    hide(Cut::test);
    hide(Cut::ready);
    hide(complete);
    hide(wait::framed);
    hide(polls::tests);
    hide(polls::preserved);
    hide(observation::continuity);
    reveal(synchronized);
    let start = lemma_start(g, pre, d, q);
    let w = start.2;
    let end = release(g, w, feed);
    let c = end.1;
    let a = load(pre, d);
    connect(g, pre, d, q, start, c, end.2, polls::tests(feed, end.0));
    receipt(g, a, q, c.history);
    (start, end)
}

/// First obtain the actual cut, then establish protection for its history.
/// No protection obligation is imposed on other cuts or schedules.
pub proof fn lemma_publish(
    g: Projection,
    pre: Fetch,
    d: Arm,
    q: Request,
    feed: spec_fn(nat) -> obs::Action,
    lane: int,
) -> (out: ((Round, Round, Cut), (nat, Cut, wait::After)))
    requires
        guard(g, pre, d),
        operands(g, pre, d, q),
        prior(pre, q),
        obs::legal(g, waiting_cut(g, pre, d).visit(0), feed),
        obs::fair(g, waiting_cut(g, pre, d).visit(0), feed),
        q.dtype == Storage::Bf16,
        0 <= lane < 32,
        input_valid(&g.op, &g.inp),
        readable_buffer(&g.op, q.desc.map.buf_id as int),
        arguments::bound(
            &g.op,
            &g.inp,
            &g.launch,
            g.binding,
            pre.ctx(),
            pre.publication.cta.init.mem,
        ),
    ensures
        synchronized(g, pre, d, q, feed, out.0, out.1),
        ({
            let a = load(pre, d);
            let c = out.1.1;
            &&& a.request(g) == Some(q) && vote::paid(g, c) && observation::continuity(a, q, c)
            &&& forall|bytes: ByteHistory| #[trigger]
                bytes.protected(g, a, q, c) ==> {
                    &&& observation::evidence(g, a, q, c, lane, bytes)
                    &&& observation::published(g, a, q, c, lane, bytes)
                }
        }),
{
    hide(guard);
    hide(operands);
    hide(prior);
    hide(load);
    hide(Fetch::ctx);
    hide(Fetch::request);
    hide(Fetch::step);
    hide(obs::legal);
    hide(obs::fair);
    hide(Cut::visit);
    hide(observation::continuity);
    hide(observation::published);
    hide(ByteHistory::protected);
    hide(input_valid);
    hide(readable_buffer);
    hide(arguments::bound);
    let out = lemma_reach(g, pre, d, q, feed);
    let a = load(pre, d);
    let c = out.1.1;
    assert forall|bytes: ByteHistory| #[trigger] bytes.protected(g, a, q, c) implies {
        &&& observation::evidence(g, a, q, c, lane, bytes)
        &&& observation::published(g, a, q, c, lane, bytes)
    } by {
        bind(g, pre, d, q, lane, bytes, c);
    }
    out
}

} // verus!
