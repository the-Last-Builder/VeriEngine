//! Publication of one elected load. The immediate try follows two contiguous
//! fragments (possibly split inside BF16); `fair` allows interleaved retries.
use super::*;
use credit::Fragment;
use grouped::publication::{self as shared_log, Issue};
use payload::halves::{
    self,
    publication::{
        self as halves_log,
        observation::{self, vote, ByteHistory},
    },
};
use publication::wait::{self, convergence};
use tile::binding::arguments;
use verimath_model::opspec::{expr::*, semantics::*, Storage};

mod controls;
pub mod fair;

verus! {

pub open spec fn fragment(g: Projection, a: Fetch, lo: int, hi: int) -> Fragment {
    Fragment {
        ticket: Ticket {
            issuer: a.ctx().coords,
            ordinal: 0,
            address: g.initial.address,
            generation: g.initial.generation,
        },
        bytes: set_int_range(lo, hi),
    }
}

pub open spec fn split(g: Projection, a: Fetch, q: Request, n: int) -> Seq<Step> {
    seq![
        a.step(),
        step(a),
        Step::Complete(fragment(g, a, 0, n)),
        Step::Complete(fragment(g, a, n, q.bytes())),
    ]
}

/// The earlier shared records and the CTA epoch are checked before the guard.
pub open spec fn prior(pre: Fetch, q: Request) -> bool {
    let z = pre.live;
    let k = halves_log::epoch(pre);
    &&& forall|h: int| 0 <= h < z.xs.len() ==> (#[trigger] z.xs[h]).visits.len() == k
    &&& forall|i: Issue| z.seen.dom().contains(i) ==> (#[trigger] z.seen[i]).generation <= k
    &&& forall|i: Issue, b: int|
        #![trigger z.seen[i].reads.contains(b)]
        #![trigger z.seen[i].writes.dom().contains(b)]
        z.seen.dom().contains(i) && (z.seen[i].reads.contains(b) || z.seen[i].writes.dom().contains(
            b,
        )) ==> 0 <= b && b % 2 == 0 && b + 2 <= 4294967296
    &&& shared_log::clear(z.seen, k, Set::empty(), halves::keys(q))
}

/// Protection depends on the service history, not the choice of a wait state.
pub open spec fn protected(
    g: Projection,
    pre: Fetch,
    d: Arm,
    q: Request,
    n: int,
    bytes: ByteHistory,
) -> bool {
    let a = load(pre, d);
    forall|w: Cut| w.history == split(g, a, q, n) ==> #[trigger] bytes.protected(g, a, q, w)
}

proof fn pay(g: Projection, a: Fetch, q: Request, n: int, x: Ledger)
    requires
        a.request(g) == Some(q),
        0 < n < q.bytes(),
        funded(g, seq![a.step(), step(a)]),
        reached(g, seq![a.step(), step(a)]) == Some(x),
        x.phase == (phase::Phase { pending: 0, debt: q.bytes(), ..g.initial }),
        x.loads.len() == 1 && x.loads[0].due == set_int_range(0, q.bytes()),
        credit::outstanding(x.loads) == q.bytes(),
    ensures
        ({
            let h = split(g, a, q, n);
            let p = h.take(3);
            let y = reached(g, p)->Some_0;
            &&& funded(g, p) && reached(g, p) == Some(y) && !complete(g, p)
            &&& credit::outstanding(y.loads) == q.bytes() - n
            &&& y.loads.len() == 1 && y.loads[0].ticket == fragment(g, a, 0, n).ticket
            &&& y.loads[0].due == set_int_range(n, q.bytes())
            &&& funded(g, h) && complete(g, h) && reached(g, h) is Some
        }),
{
    hide(Fetch::request);
    hide(tile::request);
    hide(Request::supported);
    hide(history::paid);
    hide(credit::issue_load);
    hide(issue::issue);
    hide(funded);
    hide(complete);
    hide(credit::outstanding);
    let start = seq![a.step(), step(a)];
    let load = lemma_issue(g, a, q);
    tile::footprint::lemma_bytes(q);
    assert(start.drop_last() =~= seq![a.step()]);
    assert(x.loads == load.loads);
    let f = fragment(g, a, 0, n);
    let last = fragment(g, a, n, q.bytes());
    lemma_int_range(0, n);
    lemma_int_range(n, q.bytes());
    assert(f.bytes.subset_of(x.loads[0].due));
    let y = progress::lemma_advance(g, start, x, f);
    let h = split(g, a, q, n);
    let p = h.take(3);
    assert(start.push(Step::Complete(f)) =~= p);
    assert(y.loads[0].due =~= last.bytes);
    assert(credit::enabled(y, last));
    let z = progress::lemma_advance(g, p, y, last);
    assert(h =~= p.push(Step::Complete(last)));
    assert(credit::outstanding(z.loads) == 0);
}

proof fn extend(g: Projection, w: Cut, h: Seq<Step>)
    requires
        w.ready(g),
        funded(g, h),
        reached(g, h) is Some,
    ensures
        convergence::paid(w, h).ready(g),
{
    hide(funded);
    hide(reached);
    hide(dispatch::coherent);
    hide(barrier::eligible);
    hide(spec_state_well_formed);
    hide(wait_layout);
    hide(resolve_target);
    hide(resolve_parity);
    let cut = convergence::paid(w, h);
    assert(h.take(h.len() as int) =~= h);
    assert forall|lane: int| 0 <= lane < 32 implies (#[trigger] cut.visit(lane)).waiting(g) by {
        assert(w.visit(lane).waiting(g));
    }
}

proof fn continuity(
    g: Projection,
    pre: Fetch,
    d: Arm,
    q: Request,
    first: Round,
    next: Round,
    start: Cut,
    w: Cut,
)
    requires
        guard(g, pre, d),
        prior(pre, q),
        issued(g, pre, d, q, first, next, start),
        w.live == start.live && w.cta == start.cta && w.warp == start.warp,
    ensures
        observation::continuity(load(pre, d), q, w),
        load(pre, d).warp == w.warp && load(pre, d).live.xs.len() == start.cta.warps,
        w.warp == pre.warp && w.live.seen == pre.live.seen,
        halves_log::key(load(pre, d)) == (pre.warp, pre.live.xs[pre.warp].group.round + 1),
        halves_log::epoch(load(pre, d)) == halves_log::epoch(pre),
        halves_log::key(load(pre, d)).1 + 3 == w.live.xs[pre.warp].group.round,
{
    hide(dispatch::apply);
    hide(producer::produce);
    hide(Fetch::request);
    hide(credit::outstanding);
    hide(reached);
    hide(complete);
    hide(arm::Arm::at);
    hide(publication::published);
    hide(publication::preserves);
    hide(barrier::fixed);
    hide(shared_log::clear);
    reveal(publication::available);
    let a = load(pre, d);
    let z = a.live;
    let y = w.live;
    assert forall|h: int| 0 <= h < z.xs.len() implies {
        let x = #[trigger] y.xs[h];
        &&& x.visits == z.xs[h].visits && x.visits.len() == halves_log::epoch(a)
        &&& z.xs[h].group.round <= x.group.round
    } by {
        assert(pre.live.xs[h].visits.len() == halves_log::epoch(pre));
        if h != pre.warp {
            assert(y.xs[h] == pre.live.xs[h]);
        }
    }
}

/// Project the credit for `pay` from the actual producer rounds, before
/// extending the joined warp's history with any completion fragments.
proof fn issued_credit(
    g: Projection,
    pre: Fetch,
    d: Arm,
    q: Request,
    first: Round,
    next: Round,
    start: Cut,
)
    requires
        issued(g, pre, d, q, first, next, start),
    ensures
        ({
            let a = load(pre, d);
            let h = seq![a.step(), step(a)];
            let x = next.ledger;
            &&& a.request(g) == Some(q) && start.history == h && reached(g, h) == Some(x)
            &&& x.phase == (phase::Phase { pending: 0, debt: q.bytes(), ..g.initial })
            &&& x.loads.len() == 1 && x.loads[0].due == set_int_range(0, q.bytes())
            &&& credit::outstanding(x.loads) == q.bytes()
        }),
{
    hide(dispatch::apply);
    hide(producer::produce);
    hide(spec_with_pc);
    hide(load);
    hide(Fetch::request);
    hide(Fetch::step);
    hide(step);
    hide(Request::bytes);
    hide(set_int_range);
    hide(credit::outstanding);
    hide(complete);
    hide(reached);
}

proof fn waiting_funded(g: Projection, start: Cut)
    requires
        start.ready(g),
    ensures
        funded(g, start.history),
{
    hide(funded);
    hide(reached);
    hide(Cut::visit);
    hide(reuse::Visit::waiting);
    hide(dispatch::coherent);
    hide(barrier::eligible);
    hide(warp::warp_ready);
    hide(rounds::full);
}

proof fn service_cut(g: Projection, pre: Fetch, d: Arm, q: Request, n: int) -> (out: (
    Round,
    Round,
    Cut,
    Cut,
))
    requires
        guard(g, pre, d),
        operands(g, pre, d, q),
        0 < n < q.bytes(),
    ensures
        ({
            let (first, next, start, w) = out;
            let a = load(pre, d);
            let h = split(g, a, q, n);
            let p = h.take(3);
            let y = reached(g, p)->Some_0;
            &&& issued(g, pre, d, q, first, next, start) && start.ready(g)
            &&& a.request(g) == Some(q) && w.history == h
            &&& w == convergence::paid(start, h)
            &&& w.live == start.live && w.cta == start.cta && w.warp == start.warp
            &&& w.ready(g) && complete(g, h) && vote::paid(g, w)
            &&& h.len() == 4 && h[0] == a.step()
            &&& funded(g, p) && reached(g, p) == Some(y) && !complete(g, p)
            &&& credit::outstanding(y.loads) == q.bytes() - n
            &&& y.loads.len() == 1 && y.loads[0].ticket == fragment(g, a, 0, n).ticket
            &&& y.loads[0].due == set_int_range(n, q.bytes())
        }),
{
    hide(guard);
    hide(operands);
    hide(issued);
    hide(Cut::ready);
    hide(Cut::test);
    hide(load);
    hide(Fetch::request);
    hide(Fetch::step);
    hide(step);
    hide(fragment);
    hide(Request::bytes);
    hide(set_int_range);
    hide(credit::outstanding);
    hide(complete);
    hide(reached);
    hide(funded);
    let (first, next, start) = lemma_waiting(g, pre, d, q);
    issued_credit(g, pre, d, q, first, next, start);
    waiting_funded(g, start);
    let a = load(pre, d);
    pay(g, a, q, n, next.ledger);
    let h = split(g, a, q, n);
    let w = convergence::paid(start, h);
    extend(g, start, h);
    reveal(vote::paid);
    (first, next, start, w)
}

proof fn positive(g: Projection, w: Cut, lane: int)
    requires
        vote::paid(g, w),
        0 <= lane < 32,
    ensures
        ({
            let r = vote::unanimous(g, w)->Some_0;
            &&& wait::framed(w, r.live) && r.live.seen == w.live.seen
            &&& r.live.xs[w.warp].group.round == w.live.xs[w.warp].group.round + 3
            &&& wait::executed(g, w, lane, true, r.live.xs[w.warp].group.warp.threads[lane])
        }),
{
    hide(Cut::ready);
    hide(complete);
    hide(wait::attempt);
    hide(wait::executed);
    hide(dispatch::coherent);
    hide(barrier::eligible);
    hide(reached);
    hide(credit::outstanding);
    reveal(vote::paid);
    reveal(vote::unanimous);
    let yes = convergence::yes();
    assert(yes[lane] && yes.contains(true) && !yes.contains(false));
    wait::lemma_attempt(g, w, yes);
}

#[verifier::opaque]
pub open spec fn settled(q: Request, h: Seq<Step>) -> bool {
    history::paid(h, 0) == (set_int_range(0, q.bytes()), q.bytes() as nat)
}

proof fn receipt(g: Projection, a: Fetch, q: Request, h: Seq<Step>)
    requires
        a.request(g) == Some(q),
        h.len() > 0,
        h[0] == a.step(),
        complete(g, h),
    ensures
        settled(q, h),
{
    hide(Fetch::request);
    hide(complete);
    hide(reached);
    hide(history::paid);
    hide(credit::enabled);
    hide(credit::outstanding);
    reveal(settled);
    lemma_paid(g, a, q, h);
}

proof fn bind(g: Projection, pre: Fetch, d: Arm, q: Request, lane: int, bytes: ByteHistory, w: Cut)
    requires
        q.dtype == Storage::Bf16,
        0 <= lane < 32,
        bytes.protected(g, load(pre, d), q, w),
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
        load(pre, d).request(g) == Some(q),
        vote::paid(g, w),
        w.history.len() > 0 && w.history[0] == load(pre, d).step(),
        observation::continuity(load(pre, d), q, w),
    ensures
        observation::evidence(g, load(pre, d), q, w, lane, bytes),
        observation::published(g, load(pre, d), q, w, lane, bytes),
{
    hide(Arm::next);
    hide(Fetch::request);
    hide(Fetch::step);
    hide(input_valid);
    hide(readable_buffer);
    hide(arguments::bound);
    hide(ByteHistory::protected);
    hide(observation::continuity);
    hide(observation::published);
    reveal(observation::evidence);
    observation::lemma_bind(g, load(pre, d), q, w, lane, bytes);
}

/// Keep the producer and credit replay available without expanding either
/// while reasoning about the physical reader.
#[verifier::opaque]
pub open spec fn transfer(
    g: Projection,
    pre: Fetch,
    d: Arm,
    q: Request,
    n: int,
    out: (Round, Round, Cut, Cut),
) -> bool {
    let (first, next, start, w) = out;
    let a = load(pre, d);
    &&& issued(g, pre, d, q, first, next, start) && start.ready(g)
    &&& w == convergence::paid(start, split(g, a, q, n))
    &&& w.ready(g) && complete(g, w.history) && vote::paid(g, w)
    &&& settled(q, w.history)
}

proof fn replay(g: Projection, pre: Fetch, d: Arm, q: Request, n: int) -> (out: (
    Round,
    Round,
    Cut,
    Cut,
))
    requires
        guard(g, pre, d),
        operands(g, pre, d, q),
        prior(pre, q),
        0 < n < q.bytes(),
    ensures
        transfer(g, pre, d, q, n, out),
        ({
            let a = load(pre, d);
            let w = out.3;
            &&& a.request(g) == Some(q) && vote::paid(g, w)
            &&& w.history == split(g, a, q, n)
            &&& w.history.len() > 0 && w.history[0] == a.step()
            &&& observation::continuity(a, q, w)
            &&& w.live.seen == pre.live.seen && w.warp == pre.warp
            &&& halves_log::key(a) == (pre.warp, pre.live.xs[pre.warp].group.round + 1)
            &&& halves_log::epoch(a) == halves_log::epoch(pre)
            &&& w.live.xs[pre.warp].group.round == halves_log::key(a).1 + 3
        }),
{
    hide(guard);
    hide(operands);
    hide(prior);
    hide(issued);
    hide(load);
    hide(Fetch::step);
    hide(observation::continuity);
    hide(Cut::ready);
    hide(split);
    hide(fragment);
    hide(Request::bytes);
    hide(Fetch::request);
    hide(credit::outstanding);
    hide(complete);
    hide(reached);
    hide(funded);
    hide(halves_log::key);
    hide(halves_log::epoch);
    hide(convergence::paid);
    reveal(transfer);
    let out = service_cut(g, pre, d, q, n);
    continuity(g, pre, d, q, out.0, out.1, out.2, out.3);
    receipt(g, load(pre, d), q, split(g, load(pre, d), q, n));
    out
}

/// No instruction or vote intervenes between the join and this try. The
/// projection owes all competing byte attempts, not just the final images.
pub proof fn lemma_publish(
    g: Projection,
    pre: Fetch,
    d: Arm,
    q: Request,
    n: int,
    lane: int,
    bytes: ByteHistory,
) -> (out: (Round, Round, Cut, Cut))
    requires
        guard(g, pre, d),
        operands(g, pre, d, q),
        prior(pre, q),
        q.dtype == Storage::Bf16,
        0 < n < q.bytes(),
        0 <= lane < 32,
        protected(g, pre, d, q, n, bytes),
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
        ({
            let w = out.3;
            let a = load(pre, d);
            let r = vote::unanimous(g, w)->Some_0;
            &&& transfer(g, pre, d, q, n, out)
            &&& vote::paid(g, w) && w.history == split(g, a, q, n)
            &&& observation::continuity(a, q, w) && observation::evidence(g, a, q, w, lane, bytes)
            &&& observation::published(g, a, q, w, lane, bytes)
            &&& halves_log::key(a) == (pre.warp, pre.live.xs[pre.warp].group.round + 1)
            &&& halves_log::epoch(a) == halves_log::epoch(pre)
            &&& w.live.xs[pre.warp].group.round == halves_log::key(a).1 + 3
            &&& wait::framed(w, r.live) && r.live.seen == pre.live.seen
            &&& r.live.xs[pre.warp].group.round == halves_log::key(a).1 + 6
            &&& wait::executed(g, w, lane, true, r.live.xs[pre.warp].group.warp.threads[lane])
        }),
{
    hide(guard);
    hide(operands);
    hide(prior);
    hide(load);
    hide(protected);
    hide(ByteHistory::protected);
    hide(Fetch::step);
    hide(readable_buffer);
    hide(Fetch::ctx);
    hide(observation::continuity);
    hide(wait::framed);
    hide(split);
    hide(Request::bytes);
    hide(Fetch::request);
    hide(input_valid);
    hide(arguments::bound);
    hide(observation::published);
    hide(wait::executed);
    hide(halves_log::key);
    hide(halves_log::epoch);
    let out = replay(g, pre, d, q, n);
    assert(bytes.protected(g, load(pre, d), q, out.3)) by {
        reveal(protected);
    }
    bind(g, pre, d, q, lane, bytes, out.3);
    positive(g, out.3, lane);
    out
}

} // verus!
