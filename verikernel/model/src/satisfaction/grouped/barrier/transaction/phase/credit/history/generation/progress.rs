//! Pending fragments after all producers have been accounted for. The
//! rank counts actual unserved bytes. It does not count failed polls or
//! unrelated dispatches, and it imposes no service order or fairness axiom.
use super::*;
use reuse::Visit;

pub mod observation;

verus! {

proof fn owed(loads: Seq<Load>) -> (i: int)
    requires
        outstanding(loads) > 0,
    ensures
        0 <= i < loads.len(),
        0 < loads[i].due.len() <= outstanding(loads),
    decreases loads.len(),
{
    if loads.last().due.len() > 0 {
        loads.len() - 1
    } else {
        let i = owed(loads.drop_last());
        assert(loads[i] == loads.drop_last()[i]);
        i
    }
}

/// The actual object owns every outstanding ticket, including the one
/// chosen below. No scheduler-supplied ticket or byte count is needed.
pub proof fn lemma_offer(g: Projection, h: Seq<Step>, x: Ledger) -> (f: Fragment)
    requires
        funded(g, h),
        reached(g, h) == Some(x),
        !complete(g, h),
    ensures
        enabled(x, f),
        f.bytes == x.loads[f.ticket.ordinal as int].due,
        0 < f.bytes.len() <= outstanding(x.loads),
{
    hide(tile::request);
    hide(replay);
    hide(paid);
    assert(h.take(h.len() as int) =~= h);
    lemma_prefix(g, h, h.len() as int);
    let i = owed(x.loads);
    let j = lemma_receipt(
        &g.op,
        &g.inp,
        &g.launch,
        g.binding,
        g.placement,
        g.lines,
        g.initial,
        h,
        x,
        i as nat,
    );
    let load = x.loads[i];
    assert(source(
        &g.op,
        &g.inp,
        &g.launch,
        g.binding,
        g.placement,
        g.lines,
        g.initial,
        h,
        j,
        load,
    ));
    let origin = lemma_prefix(g, h, j);
    assert(origin.phase.generation == x.phase.generation);
    assert(load.ticket.address == x.phase.address);
    Fragment { ticket: load.ticket, bytes: load.due }
}

proof fn append(g: Projection, h: Seq<Step>, i: int, w: Work, f: Fragment)
    requires
        0 <= i <= h.len(),
        suffix(g, h, i) == Some(w),
        f.bytes.len() > 0,
    ensures
        suffix(g, h.push(Step::Complete(f)), i) == Some(
            Work { service: w.service + f.bytes.len(), ..w },
        ),
    decreases h.len() - i,
{
    hide(arrival);
    hide(tile::request);
    if i < h.len() {
        append(g, h, i + 1, suffix(g, h, i + 1)->Some_0, f);
    } else {
        let next = h.push(Step::Complete(f));
        assert(suffix(g, next, i + 1) == Some(w));
    }
}

/// This holds for *every* enabled service, not just the full-ticket offer.
/// The resulting history is still a legal input to the same progress proof.
pub proof fn lemma_advance(g: Projection, h: Seq<Step>, x: Ledger, f: Fragment) -> (y: Ledger)
    requires
        funded(g, h),
        reached(g, h) == Some(x),
        enabled(x, f),
    ensures
        !complete(g, h),
        service(x, f) == Some(y),
        reached(g, h.push(Step::Complete(f))) == Some(y),
        funded(g, h.push(Step::Complete(f))),
        outstanding(y.loads) + f.bytes.len() == outstanding(x.loads),
        outstanding(y.loads) < outstanding(x.loads),
        complete(g, h.push(Step::Complete(f))) == (outstanding(y.loads) == 0),
{
    hide(issue_load);
    hide(issue::issue);
    hide(tile::request);
    hide(service);
    assert(h.take(h.len() as int) =~= h);
    lemma_prefix(g, h, h.len() as int);
    if complete(g, h) {
        lemma_close(g, h);
        let load = x.loads[f.ticket.ordinal as int];
        assert(load.due == Set::<int>::empty());
        assert(f.bytes =~= Set::<int>::empty());
        assert(false);
    }
    let w = suffix(g, h, 0)->Some_0;
    let y = lemma_service(x, suffix(g, h, h.len() as int)->Some_0.future, f);
    let next = h.push(Step::Complete(f));
    assert(next.drop_last() =~= h);
    append(g, h, 0, w, f);
    y
}

/// A constructive witness complements strict descent for arbitrary choices.
/// No new producer, thread snapshot, or relabeling of an old ticket.
pub proof fn lemma_drain(g: Projection, h: Seq<Step>, x: Ledger) -> (end: Seq<Step>)
    requires
        funded(g, h),
        reached(g, h) == Some(x),
    ensures
        h.len() <= end.len() <= h.len() + outstanding(x.loads),
        end.take(h.len() as int) == h,
        forall|i: int| h.len() <= i < end.len() ==> #[trigger] end[i] is Complete,
        complete(g, end),
    decreases outstanding(x.loads),
{
    hide(replay);
    hide(suffix);
    if complete(g, h) {
        assert(h.take(h.len() as int) =~= h);
        h
    } else {
        let f = lemma_offer(g, h, x);
        let y = lemma_advance(g, h, x, f);
        let next = h.push(Step::Complete(f));
        let end = lemma_drain(g, next, y);
        assert(end.take(h.len() as int) =~= h) by {
            assert forall|i: int| 0 <= i < h.len() implies #[trigger] end[i] == h[i] by {
                assert(end.take(next.len() as int)[i] == next[i]);
            }
        }
        assert(end.take(next.len() as int)[h.len() as int] == Step::Complete(f));
        end
    }
}

/// Reuse the *same* retry operand and state at the end of the service
/// interval. A positive observation becomes possible, not compulsory.
pub proof fn lemma_ready(g: Projection, v: Visit) -> (h: Seq<Step>)
    requires
        v.waiting(g),
        funded(g, v.history),
        reached(g, v.history) is Some,
    ensures
        v.history.len() <= h.len() <= v.history.len() + outstanding(
            reached(g, v.history)->Some_0.loads,
        ),
        h.take(v.history.len() as int) == v.history,
        forall|i: int| v.history.len() <= i < h.len() ==> #[trigger] h[i] is Complete,
        complete(g, h),
        reuse::linked(g, Visit { history: h, ..v }, reuse::at(g, 1).initial),
        poll(
            &g.launch,
            g.placement,
            g.lines,
            v.ctx,
            v.pre,
            reached(g, h)->Some_0.phase,
            false,
        ) is Some,
{
    hide(poll);
    hide(replay);
    hide(reuse::linked);
    let h = lemma_drain(g, v.history, reached(g, v.history)->Some_0);
    let next = Visit { history: h, ..v };
    assert(h.take(h.len() as int) =~= h);
    reuse::lemma_wait(g, next, h.len() as int);
    h
}

} // verus!
