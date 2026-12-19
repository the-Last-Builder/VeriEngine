//! A published first copy and the next arrival by its elected lane. The
//! two CTA rounds are contiguous; no other issue or service intervenes.
//! Neither dispatch nor the ledger may choose a new set of lane snapshots.
use super::*;
use phase::{issue, Change};
use publication::producer::{self, Round};

pub mod elected;

verus! {

pub open spec fn step(a: Fetch) -> Step {
    let s = spec_with_pc(a.thread(), a.thread().pc + 1);
    Step::Arrive(s, spec_with_pc(s, s.pc + 1))
}

/// Count the box, including out-of-bounds zero fill. For a fresh single
/// arrival phase, too few or too many expected bytes cannot fund the pair.
pub proof fn lemma_count(g: Projection, a: Fetch, q: Request, n: u32)
    requires
        a.request(g) == Some(q),
        g.initial.expected == 1,
        ({
            let t = spec_with_pc(a.thread(), a.thread().pc + 1);
            &&& t.pc < g.lines.len() && g.lines[t.pc as int] is Inst
            &&& phase::arrival(
                &g.launch,
                g.placement,
                t,
                g.lines[t.pc as int]->Inst_inst,
                g.initial.address,
            ) == Some(Change::Arrive(n))
        }),
    ensures
        funded(g, seq![a.step(), step(a)]) <==> n == q.bytes(),
{
    // The published prefix and the ticket's payment set have already been
    // checked by lemma_issue. Neither participates in the byte equation.
    hide(publication::available);
    hide(history::paid);
    hide(Fetch::request);
    hide(tile::request);
    hide(Request::supported);
    hide(phase::arrival);
    hide(history::replay);
    lemma_issue(g, a, q);
    tile::footprint::lemma_bytes(q);
    reveal_with_fuel(suffix, 3);
    let h = seq![a.step(), step(a)];
    let w = suffix(g, h, 0)->Some_0;
    assert(suffix(g, h, 0) == Some(w));
    assert(w.future.arrivals == 1 && w.future.unissued == q.bytes() && w.future.expect == n);
}

/// Only require control edges of the other lanes at each cut, not that
/// the arrival succeeds or that the resulting projection is funded.
pub proof fn lemma_dispatch(g: Projection, a: Fetch, q: Request) -> (out: (Round, Round))
    requires
        a.request(g) == Some(q),
        g.initial.expected == 1,
        ({
            let b = a.publication.cta;
            let first = producer::lift(&g.launch, b, a.live, a.warp, a.lane)->Some_0;
            &&& producer::peers(b, a.live, a.warp, a.lane)
            &&& producer::peers(b, first, a.warp, a.lane)
        }),
        ({
            let t = spec_with_pc(a.thread(), a.thread().pc + 1);
            &&& t.pc < g.lines.len() && g.lines[t.pc as int] is Inst
            &&& phase::arrival(
                &g.launch,
                g.placement,
                t,
                g.lines[t.pc as int]->Inst_inst,
                g.initial.address,
            ) == Some(Change::Arrive(q.bytes() as u32))
        }),
    ensures
        ({
            let (first, next) = out;
            let b = a.publication.cta;
            let x = a.warp;
            let t = a.lane;
            let h = seq![a.step(), step(a)];
            let y = next.ledger;
            &&& producer::produce(g, b, a.live, x, t, Seq::empty()) == Some(first)
            &&& producer::produce(g, b, first.live, x, t, seq![a.step()]) == Some(next)
            &&& first.step == a.step() && next.step == step(a)
            &&& funded(g, h) && reached(g, h) == Some(y) && !complete(g, h)
            &&& y.phase == (phase::Phase { pending: 0, debt: q.bytes(), ..g.initial })
            &&& y.loads == first.ledger.loads && y.loads.len() == 1 && y.loads[0].request == q
            &&& y.loads[0].due == set_int_range(0, q.bytes())
            &&& credit::outstanding(y.loads) == q.bytes() > 0
            &&& next.live.xs[x].group.round == a.live.xs[x].group.round + 2
            &&& next.live.xs[x].group.warp.threads[t] == step(a)->Arrive_1
        }),
{
    hide(publication::request);
    hide(publication::available);
    hide(producer::peers);
    hide(tile::request);
    hide(Request::supported);
    hide(spec_step);
    hide(history::replay);
    hide(history::paid);
    hide(placement::admissible);
    hide(resolve_target);
    hide(credit::issue_load);
    hide(phase::arrival);
    hide(suffix);
    let w = a.publication;
    let b = w.cta;
    let x = a.warp;
    let lane = a.lane;
    let l = &g.launch;
    let m = lemma_issue(g, a, q);
    tile::footprint::lemma_bytes(q);
    lemma_count(g, a, q, q.bytes() as u32);
    let first = producer::lemma_first(g, w, a.prefix, a.live, x, lane, q);
    producer::lemma_produce(g, b, a.live, x, lane, Seq::empty(), first);
    producer::lemma_frame(l, b, a.live, x, lane, first.live, lane);
    assert(first.step == a.step() && first.ledger == m);
    let z = first.live;
    let s = z.xs[x].group.warp.threads[lane];
    assert(s == spec_with_pc(a.thread(), a.thread().pc + 1));
    assert(phase::change(g.initial, Change::Arrive(q.bytes() as u32)) is Some);
    assert(issue::issue(l, g.placement, b.lines, s, Some(m.phase)) is Some);
    assert(producer::lift(l, b, z, x, lane) is Some);
    let h = seq![a.step()];
    let result = producer::produce(g, b, z, x, lane, h);
    assert(result is Some);
    let next = result->Some_0;
    producer::lemma_produce(g, b, z, x, lane, h, next);
    if next.step is Load {
        assert(b.lines[s.pc as int]->Inst_inst is TmaLoadG2S);
        reveal(phase::arrival);
        assert(false);
    }
    assert(next.step == step(a));
    assert(h.push(next.step) =~= seq![a.step(), step(a)]);
    if complete(g, h.push(next.step)) {
        lemma_close(g, h.push(next.step));
        assert(false);
    }
    (first, next)
}

} // verus!
