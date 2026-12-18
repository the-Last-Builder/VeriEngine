//! Pay all but the last high byte, retry, then pay exactly that byte.
use super::*;
use credit::Fragment;

verus! {

pub(super) open spec fn fragment(a: Fetch, lo: int, hi: int) -> Fragment {
    Fragment {
        ticket: Ticket { issuer: a.ctx().coords, ordinal: 0, address: 144, generation: 0 },
        bytes: set_int_range(lo, hi),
    }
}

pub(super) open spec fn history_of(a: Fetch) -> Seq<Step> {
    seq![
        a.step(),
        arrival::step(a),
        Step::Complete(fragment(a, 0, 15)),
        Step::Complete(fragment(a, 15, 16)),
    ]
}

proof fn replay(g: Projection, a: Fetch, q: Request) -> (r: publication::producer::Round)
    requires
        issued_at(g, a, q),
    ensures
        ({
            let h = history_of(a);
            let pre = h.take(3);
            let x = reached(g, pre)->Some_0;
            &&& complete(g, h) && funded(g, pre) && reached(g, pre) == Some(x)
            &&& x.phase.generation == 0 && x.phase.debt == 1 && x.phase.pending == 0
                && x.phase.observed
            &&& x.loads[0].due == set_int_range(15, 16) && credit::outstanding(x.loads) == 1
            &&& history::paid(pre, 0) == (set_int_range(0, 15), 15nat)
            &&& credit::enabled(x, fragment(a, 15, 16))
            &&& r.live == fetch::live(11, 11, 9)
            &&& publication::producer::produce(
                g,
                a.publication.cta,
                fetch::live(10, 15, 8),
                0,
                0,
                seq![a.step()],
            ) == Some(r)
        }),
{
    hide(Fetch::request);
    hide(tile::request);
    hide(Request::supported);
    hide(payload::permitted);
    hide(publication::available);
    hide(placement::binding);
    hide(credit::issue_load);
    hide(publication::producer::produce);
    hide(fetch::live);
    hide(fetch::peer_path);
    hide(spec_state_well_formed);
    hide(wait_layout);
    let ticket = lemma_issue(g, a, q);
    let r = fetch::dispatch(g, a, q);
    assert(r.ledger.loads == ticket.loads);
    let expect = seq![a.step(), arrival::step(a)];
    let y = r.ledger;
    assert(reached(g, expect) == Some(y) && y.phase.pending == 0 && y.phase.debt == 16);
    let f = fragment(a, 0, 15);
    let last = fragment(a, 15, 16);
    lemma_int_range(0, 16);
    lemma_int_range(0, 15);
    lemma_int_range(15, 16);
    assert(f.bytes.subset_of(y.loads[0].due));
    assert(credit::enabled(y, f));
    let h = history_of(a);
    let pre = h.take(3);
    assert(pre.drop_last() =~= expect);
    let z = reached(g, pre)->Some_0;
    assert(funded(g, expect));
    let partial = progress::lemma_advance(g, expect, y, f);
    assert(expect.push(Step::Complete(f)) =~= pre);
    assert(partial == z && z.phase.debt == 1);
    assert(z.loads[0].due =~= last.bytes);
    assert(!credit::enabled(z, f)) by {
        assert(f.bytes.contains(0) && !z.loads[0].due.contains(0));
    }
    assert(credit::enabled(z, last));
    let finish = progress::lemma_advance(g, pre, z, last);
    assert(h =~= pre.push(Step::Complete(last)));
    assert(credit::outstanding(finish.loads) == 0);
    assert(complete(g, h));
    let cut = lemma_prefix(g, h, 3);
    assert(cut == z && credit::outstanding(z.loads) == 1);
    assert(expect.drop_last() =~= seq![a.step()]);
    assert(history::paid(expect, 0) == (Set::<int>::empty(), 0nat));
    assert(history::paid(pre, 0).0 =~= f.bytes);
    r
}

pub(super) proof fn split(g: Projection, a: Fetch, q: Request) -> (h: Seq<Step>)
    requires
        issued_at(g, a, q),
    ensures
        h == history_of(a),
        complete(g, h),
        history::paid(h, 0) == (set_int_range(0, 16), 16nat),
{
    hide(Fetch::request);
    hide(tile::request);
    hide(Request::supported);
    hide(payload::permitted);
    hide(history::replay);
    hide(history::paid);
    hide(suffix);
    hide(placement::binding);
    hide(phase::poll);
    hide(wait_layout);
    let r = replay(g, a, q);
    retirement::finish(g, a, q, r);
    let h = history_of(a);
    let t = spec_with_pc(a.thread(), 10);
    let s = spec_with_pc(t, t.pc + 1);
    assert(h[1] == Step::Arrive(t, s) && s.pc == 11);
    assert(spec_state_well_formed(s) && pred().id < s.p.len());
    assert(resolve_target(&g.launch, g.placement, s, target()) == Some(144int));
    assert(resolve_parity(s, parity()) == Some(0int));
    let x = lemma_wait(g, a, q, h, 3, 0, s, target(), parity(), pred(), true);
    assert(phase::poll(&g.launch, g.placement, g.lines, a.ctx(), s, x.phase, true) is None);
    lemma_wait(g, a, q, h, 3, 0, s, target(), parity(), pred(), false);
    let back = phase::poll(&g.launch, g.placement, g.lines, a.ctx(), s, x.phase, false);
    assert(back == Some((x.phase, spec_set_p(s, 0, false))));
    let retry = back->Some_0.1;
    assert(retry.pc == 11 && spec_current_p(retry, pred()) == Ok(false));
    assert(spec_state_well_formed(retry));
    assert(resolve_target(&g.launch, g.placement, retry, target()) == Some(144int));
    assert(resolve_parity(retry, parity()) == Some(0int));
    let visit = reuse::Visit {
        history: h.take(3),
        ctx: a.ctx(),
        pre: retry,
        target: target(),
        parity: parity(),
        pred: pred(),
    };
    assert(visit.waiting(g));
    progress::observation::controls::lemma_last_byte(g, visit, 7);
    let paid = progress::lemma_ready(g, visit);
    assert(paid.len() == 4) by {
        if paid.len() == 3 {
            assert(paid =~= h.take(3));
            lemma_close(g, paid);
            assert(false);
        }
    }
    let y = lemma_paid(g, a, q, h);
    assert(y.loads[0].ticket == fragment(a, 15, 16).ticket && y.loads[0].pc == 9);
    assert(y.loads[0].request == q && y.loads[0].due == Set::<int>::empty());
    assert(h.take(4) =~= h);
    lemma_wait(g, a, q, h, 4, 0, retry, target(), parity(), pred(), true);
    let done = phase::poll(&g.launch, g.placement, g.lines, a.ctx(), retry, y.phase, true);
    assert(done == Some(
        (phase::Phase { generation: 1, ..g.initial }, spec_with_pc(spec_set_p(retry, 0, true), 14)),
    ));
    assert(spec_current_p(done->Some_0.1, pred()) == Ok(true));
    h
}

} // verus!
