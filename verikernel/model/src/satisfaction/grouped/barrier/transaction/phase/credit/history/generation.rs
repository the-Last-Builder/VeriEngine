//! A finite projection on one placed barrier between initialization (or
//! observation of the preceding generation) and the next successful wait.
//! The enclosing run still owes that fresh object, the exact projection and
//! thread continuity. Neither finite service nor publication is inferred
//! from the fact that an instruction was issued.
use super::*;

mod controls;
pub mod progress;
pub mod reuse;

verus! {

pub ghost struct Projection {
    pub op: OpSpec,
    pub inp: InputState,
    pub launch: CoreLaunch,
    pub binding: Binding,
    pub placement: Placement,
    pub lines: Seq<FlatPtxLine>,
    pub initial: Phase,
}

pub open spec fn reached(g: Projection, h: Seq<Step>) -> Option<Ledger> {
    replay(&g.op, &g.inp, &g.launch, g.binding, g.placement, g.lines, g.initial, h)
}

/// Count service independently of obligations. An equal byte count alone
/// does not identify a ticket, exclude overlap, or justify a completion.
pub ghost struct Work {
    pub future: Outside,
    pub service: nat,
}

pub open spec fn suffix(g: Projection, h: Seq<Step>, i: int) -> Option<Work>
    decreases h.len() - i,
{
    if i >= h.len() {
        Some(Work { future: Outside { arrivals: 0, expect: 0, unissued: 0, other: 0 }, service: 0 })
    } else if let Some(t) = suffix(g, h, i + 1) {
        let r = t.future;
        match h[i] {
            Step::Load(ctx, s, _) => match tile::request(
                &g.op,
                &g.inp,
                &g.launch,
                g.binding,
                g.placement,
                g.lines,
                ctx,
                s,
            ) {
                Some(q) if q.barrier == Some(g.initial.address) && q.bytes() > 0 => Some(
                    Work { future: Outside { unissued: r.unissued + q.bytes() as nat, ..r }, ..t },
                ),
                _ => None,
            },
            Step::Arrive(s, _) if s.pc < g.lines.len()
                && g.lines[s.pc as int] is Inst => match arrival(
                &g.launch,
                g.placement,
                s,
                g.lines[s.pc as int]->Inst_inst,
                g.initial.address,
            ) {
                Some(Change::Arrive(n)) => Some(
                    Work {
                        future: Outside {
                            arrivals: r.arrivals + 1,
                            expect: r.expect + n as nat,
                            ..r
                        },
                        ..t
                    },
                ),
                _ => None,
            },
            Step::Complete(f) if f.bytes.len() > 0 => Some(
                Work { service: t.service + f.bytes.len(), ..t },
            ),
            _ => None,
        }
    } else {
        None
    }
}

/// Count all projected issues and participants, but allow a service deficit.
/// This is independent of whether the suffix can actually be executed.
pub open spec fn funded(g: Projection, h: Seq<Step>) -> bool {
    match suffix(g, h, 0) {
        Some(w) => balance::balanced(g.initial, remaining(Seq::empty(), w.future)) && w.service
            <= w.future.unissued,
        None => false,
    }
}

/// A complete schedule needs both an exact numerical budget and successful
/// replay of the steps, including both thread snapshots and fragment identities.
/// No phase transition or empty ledger is a premise.
pub open spec fn complete(g: Projection, h: Seq<Step>) -> bool {
    let w = suffix(g, h, 0)->Some_0;
    &&& funded(g, h)
    &&& w.service == w.future.unissued
    &&& reached(g, h) is Some
}

proof fn lemma_suffix(g: Projection, h: Seq<Step>, i: int, w: Work)
    requires
        0 <= i <= h.len(),
        suffix(g, h, i) == Some(w),
    ensures
        w.future.other == 0,
        w.future.arrivals == 0 ==> w.future.expect == 0,
        w.future.arrivals + w.future.unissued + w.service == 0 <==> i == h.len(),
    decreases h.len() - i,
{
    hide(tile::request);
    hide(arrival);
    if i < h.len() {
        let t = suffix(g, h, i + 1)->Some_0;
        lemma_suffix(g, h, i + 1, t);
    }
}

pub proof fn lemma_take(g: Projection, h: Seq<Step>, i: int)
    requires
        reached(g, h) is Some,
        0 <= i <= h.len(),
    ensures
        reached(g, h.take(i)) is Some,
    decreases h.len(),
{
    hide(issue_load);
    hide(issue::issue);
    hide(service);
    if i == h.len() {
        assert(h.take(i) =~= h);
    } else {
        lemma_take(g, h.drop_last(), i);
        assert(h.drop_last().take(i) =~= h.take(i));
    }
}

/// A load merely transfers credit between the two summands. Both counters
/// and the actual outstanding sets participate in the other two cases.
proof fn lemma_step(g: Projection, h: Seq<Step>, i: int, x: Ledger, y: Ledger, w: Work)
    requires
        0 <= i < h.len(),
        reached(g, h.take(i)) == Some(x),
        reached(g, h.take(i + 1)) == Some(y),
        suffix(g, h, i) == Some(w),
        x.phase.address == g.initial.address,
        accounted(x, w.future),
    ensures
        suffix(g, h, i + 1) is Some,
        ({
            let t = suffix(g, h, i + 1)->Some_0;
            &&& preserved(x.phase, y, t.future)
            &&& remaining(y.loads, t.future).credit + w.service == remaining(
                x.loads,
                w.future,
            ).credit + t.service
        }),
{
    hide(tile::request);
    hide(Request::supported);
    hide(arrival);
    hide(change);
    let next = h.take(i + 1);
    assert(next.drop_last() =~= h.take(i));
    assert(next.last() == h[i]);
    let t = suffix(g, h, i + 1)->Some_0;
    lemma_suffix(g, h, i + 1, t);
    match h[i] {
        Step::Load(ctx, s, post) => {
            lemma_issue_load(
                &g.op,
                &g.inp,
                &g.launch,
                g.binding,
                g.placement,
                g.lines,
                ctx,
                s,
                x,
                y,
                post,
            );
            lemma_reserve(x, y, w.future, t.future);
            assert(!balance::empty(remaining(y.loads, t.future)));
        },
        Step::Arrive(s, _) => {
            let d = arrival(
                &g.launch,
                g.placement,
                s,
                g.lines[s.pc as int]->Inst_inst,
                x.phase.address,
            )->Some_0;
            lemma_arrival(&g.launch, g.placement, g.lines, s, x, w.future, d->Arrive_0, t.future);
        },
        Step::Complete(f) => {
            lemma_service(x, w.future, f);
        },
    }
}

/// At any reached cut, dues plus unissued boxes equal future service plus
/// the overall service deficit. Even a suffix consisting only of completions
/// keeps this generation open. No successful continuation is required.
pub proof fn lemma_prefix(g: Projection, h: Seq<Step>, i: int) -> (y: Ledger)
    requires
        funded(g, h),
        0 <= i <= h.len(),
        reached(g, h.take(i)) is Some,
    ensures
        reached(g, h.take(i)) == Some(y),
        suffix(g, h, i) is Some,
        ({
            let w = suffix(g, h, i)->Some_0;
            let total = suffix(g, h, 0)->Some_0;
            &&& w.future.other == 0
            &&& outstanding(y.loads) + w.future.unissued == w.service + total.future.unissued
                - total.service
            &&& preserved(g.initial, y, w.future)
            &&& balance::empty(remaining(y.loads, w.future)) <==> i == h.len() && total.service
                == total.future.unissued
            &&& i < h.len() ==> y.phase.generation == g.initial.generation && accounted(y, w.future)
        }),
    decreases i,
{
    hide(issue_load);
    hide(issue::issue);
    hide(service);
    let y = reached(g, h.take(i))->Some_0;
    let w = suffix(g, h, i)->Some_0;
    if i == 0 {
        lemma_suffix(g, h, 0, w);
        assert(y.loads.len() == 0);
        assert(accounted(y, w.future));
        assert(!balance::empty(remaining(y.loads, w.future)));
    } else {
        lemma_take(g, h.take(i), i - 1);
        assert(h.take(i).take(i - 1) =~= h.take(i - 1));
        let x = lemma_prefix(g, h, i - 1);
        let prev = suffix(g, h, i - 1)->Some_0;
        lemma_step(g, h, i - 1, x, y, prev);
        lemma_suffix(g, h, i, w);
    }
    y
}

/// Recover a prior fragment from the multiset count's accompanying union.
proof fn lemma_paid(h: Seq<Step>, k: int, f: Fragment)
    requires
        0 <= k < h.len(),
        h[k] == Step::Complete(f),
    ensures
        f.bytes.subset_of(paid(h, f.ticket.ordinal).0),
    decreases h.len(),
{
    if k + 1 < h.len() {
        assert(h.drop_last()[k] == h[k]);
        lemma_paid(h.drop_last(), k, f);
    } else {
        assert(h.last() == h[k]);
    }
}

/// At every completion the fragment belongs to an earlier fetched load,
/// with its exact dynamic ticket, and not one byte has already been paid.
pub proof fn lemma_fragment(g: Projection, h: Seq<Step>, i: int, f: Fragment) -> (j: int)
    requires
        funded(g, h),
        0 <= i < h.len(),
        reached(g, h.take(i + 1)) is Some,
        h[i] == Step::Complete(f),
    ensures
        ({
            let pre = h.take(i);
            let x = reached(g, pre)->Some_0;
            let k = f.ticket.ordinal;
            let load = x.loads[k as int];
            &&& reached(g, pre) == Some(x) && enabled(x, f)
            &&& load.ticket == f.ticket && f.ticket.generation == g.initial.generation
            &&& 0 <= j < i && source(
                &g.op,
                &g.inp,
                &g.launch,
                g.binding,
                g.placement,
                g.lines,
                g.initial,
                pre,
                j,
                load,
            )
            &&& f.bytes.subset_of(set_int_range(0, load.request.bytes()))
            &&& f.bytes.disjoint(paid(pre, k).0)
            &&& paid(h.take(i + 1), k).1 == paid(pre, k).1 + f.bytes.len()
            &&& forall|a: int|
                0 <= a < i ==> match #[trigger] h[a] {
                    Step::Complete(r) if r.ticket == f.ticket => f.bytes.disjoint(r.bytes),
                    _ => true,
                }
        }),
{
    hide(tile::request);
    hide(issue::issue);
    hide(issue_load);
    let pre = h.take(i);
    let next = h.take(i + 1);
    assert(next.drop_last() =~= pre);
    assert(next.last() == h[i]);
    let x = lemma_prefix(g, h, i);
    assert(enabled(x, f));
    let k = f.ticket.ordinal;
    let j = lemma_receipt(
        &g.op,
        &g.inp,
        &g.launch,
        g.binding,
        g.placement,
        g.lines,
        g.initial,
        pre,
        x,
        k,
    );
    assert(f.bytes.disjoint(paid(pre, k).0));
    assert forall|a: int| 0 <= a < i implies match #[trigger] h[a] {
        Step::Complete(r) if r.ticket == f.ticket => f.bytes.disjoint(r.bytes),
        _ => true,
    } by {
        if let Step::Complete(r) = h[a] {
            assert(pre[a] == h[a]);
            lemma_paid(pre, a, r);
        }
    }
    j
}

/// The unique closing transition resets the lifted phase, not just parity.
/// For each issued occurrence the union and the count (with multiplicity)
/// both cover the full box, including any zero-filled lanes.
pub proof fn lemma_close(g: Projection, h: Seq<Step>) -> (y: Ledger)
    requires
        complete(g, h),
    ensures
        h.len() > 0,
        reached(g, h) == Some(y),
        y.phase == (Phase { generation: g.initial.generation + 1, observed: false, ..g.initial }),
        outstanding(y.loads) == 0,
        suffix(g, h, h.len() as int) == Some(
            Work { future: Outside { arrivals: 0, expect: 0, unissued: 0, other: 0 }, service: 0 },
        ),
        forall|i: int|
            0 <= i < y.loads.len() ==> {
                let load = #[trigger] y.loads[i];
                &&& load.ticket.ordinal == i && load.ticket.address == g.initial.address
                &&& load.ticket.generation == g.initial.generation
                &&& load.due == Set::<int>::empty()
                &&& paid(h, i as nat).0 == set_int_range(0, load.request.bytes())
                &&& paid(h, i as nat).1 == load.request.bytes()
                &&& exists|j: int| #[trigger]
                    source(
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
                    )
            },
{
    hide(tile::request);
    hide(issue::issue);
    hide(issue_load);
    hide(service);
    assert(h.take(h.len() as int) =~= h);
    let y = lemma_prefix(g, h, h.len() as int);
    assert forall|i: int| 0 <= i < y.loads.len() implies {
        let load = #[trigger] y.loads[i];
        &&& load.ticket.ordinal == i && load.ticket.address == g.initial.address
        &&& load.ticket.generation == g.initial.generation
        &&& load.due == Set::<int>::empty()
        &&& paid(h, i as nat).0 == set_int_range(0, load.request.bytes())
        &&& paid(h, i as nat).1 == load.request.bytes()
        &&& exists|j: int| #[trigger]
            source(&g.op, &g.inp, &g.launch, g.binding, g.placement, g.lines, g.initial, h, j, load)
    } by {
        let j = lemma_receipt(
            &g.op,
            &g.inp,
            &g.launch,
            g.binding,
            g.placement,
            g.lines,
            g.initial,
            h,
            y,
            i as nat,
        );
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
            y.loads[i],
        ));
        lemma_prefix(g, h, j);
    }
    y
}

} // verus!
