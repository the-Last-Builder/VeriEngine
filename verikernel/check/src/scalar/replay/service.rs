//! Extend the reached service history one selection at a time. Only work
//! consults a request; retirement consumes neither an issue nor a round.
use super::epochs;
use crate::model_proofs::satisfaction_realization::realization::*;
use verikernel_model::launch::{placement, CoreLaunch};
use verikernel_model::satisfaction::{
    grid::joint,
    grouped::{
        self,
        barrier::{self, *},
        publication::*,
        realization::*,
        work, Group, Status,
    },
};
use verikernel_model::warp::{
    matrix::values::MatrixValues,
    rounds::{words, WarpState},
};
use vstd::prelude::*;

verus! {

pub(super) open spec fn fresh(z: Live) -> bool {
    &&& z.views.len() == z.xs.len()
    &&& forall|h: int| 0 <= h < z.views.len() ==> (#[trigger] z.views[h]).len() == 32
    &&& forall|i: Issue| #[trigger]
        z.seen.dom().contains(i) ==> 0 <= i.0 < z.xs.len() && i.1 < z.xs[i.0].group.round
}

pub(super) proof fn lemma_start(b: Cta, l: &CoreLaunch, p: placement::Placement, q: Requests) -> (z:
    Live)
    requires
        fixed(b),
        placement::admissible(l, p),
        b.contexts[0].target_arch == l.target_arch,
    ensures
        execute(l, p, b, q, Seq::empty()) == Some(z),
        fresh(z),
        epochs::frontier(b, z.xs, 0, 0, None),
        z.xs == run(b, Seq::empty()),
        z.views == Seq::new(b.warps, |_: int| words::start()),
        z.seen == Map::<Issue, Access>::empty(),
{
    hide(placement::admissible);
    hide(service);
    epochs::lemma_start(b);
    execute(l, p, b, q, Seq::empty())->Some_0
}

pub(super) proof fn lemma_selected(b: Cta, k: nat, g: int, end: Option<Option<nat>>, z: Live)
    requires
        fresh(z),
        epochs::frontier(b, z.xs, k, g, end),
        g < b.warps,
    ensures
        eligible(b, z.xs, g),
        z.xs[g].visits.len() == k,
        !z.seen.dom().contains((g, z.xs[g].group.round)),
{
    epochs::lemma_peer(b, z.xs, k, g, end, g);
}

/// An ordinary service only changes the selected warp. A successful
/// aggregate step alone would not imply this frame.
pub(super) proof fn lemma_frame(
    b: Cta,
    l: &CoreLaunch,
    p: placement::Placement,
    q: Requests,
    g: int,
    z: Live,
    t: Live,
)
    requires
        service(l, p, b, q, z, g) == Some(t),
        0 <= g < z.xs.len() == z.views.len(),
    ensures
        t.xs == z.xs.update(g, t.xs[g]),
        t.views == z.views.update(g, t.views[g]),
{
    hide(eligible);
    hide(safe_issue);
    hide(response);
    hide(step);
    hide(at_work);
    hide(words::advance);
    hide(publish);
}

proof fn lemma_commit(
    b: Cta,
    l: &CoreLaunch,
    p: placement::Placement,
    q: Requests,
    s: Seq<int>,
    g: int,
    z: Live,
    t: Live,
)
    requires
        execute(l, p, b, q, s) == Some(z),
        fresh(z),
        0 <= g < z.xs.len(),
        service(l, p, b, q, z, g) == Some(t),
        t.xs == z.xs.update(g, t.xs[g]),
        t.views == z.views.update(g, t.views[g]),
        t.views[g].len() == 32,
        z.xs[g].group.round <= t.xs[g].group.round,
        forall|i: Issue| #[trigger]
            t.seen.dom().contains(i) ==> z.seen.dom().contains(i) || (i == (g, z.xs[g].group.round)
                && i.1 < t.xs[g].group.round),
    ensures
        execute(l, p, b, q, s.push(g)) == Some(t),
        fresh(t),
{
    hide(service);
    hide(fixed);
    hide(placement::admissible);
    crate::model_proofs::satisfaction_realization::dispatch::lemma_ordinary(l, p, b, q, z, g, t);
    lemma_select(l, p, b, q, s, g);
    assert forall|i: Issue| #[trigger] t.seen.dom().contains(i) implies 0 <= i.0 < t.xs.len() && i.1
        < t.xs[i.0].group.round by {
        if i.0 != g {
            assert(t.xs[i.0] == z.xs[i.0]);
        }
    }
}

pub(super) proof fn lemma_work(
    b: Cta,
    l: &CoreLaunch,
    p: placement::Placement,
    q: Requests,
    s: Seq<int>,
    k: nat,
    front: int,
    g: int,
    end: Option<Option<nat>>,
    z: Live,
    y: work::Reply,
) -> (t: Live)
    requires
        execute(l, p, b, q, s) == Some(z),
        fresh(z),
        epochs::frontier(b, z.xs, k, front, end),
        front <= g < b.warps,
        ({
            let x = z.xs[g];
            let w = x.group.warp;
            let (r, d) = footprint_at(b.lines[w.threads[0].pc as int]->Inst_inst, w);
            &&& work::evaluate(
                l,
                p,
                b,
                g,
                x,
                bits(z.seen, k),
                MatrixValues { packed: z.views[g], shared: ideals(z.seen, k) },
                q((g, x.group.round)),
            ) == Some(y)
            &&& clear(z.seen, k, r, d)
        }),
    ensures
        service(l, p, b, q, z, g) == Some(t),
        execute(l, p, b, q, s.push(g)) == Some(t),
        fresh(t),
        epochs::frontier(b, t.xs, k, front, end),
        ({
            let x = z.xs[g];
            &&& t.xs == z.xs.update(
                g,
                Local {
                    group: Group { round: x.group.round + 1, warp: y.warp, status: Status::Ready },
                    ..x
                },
            )
            &&& t.views == z.views.update(g, y.packed)
            &&& t.seen == publish(z.seen, (g, x.group.round), y.event)
        }),
{
    hide(execute);
    hide(step);
    hide(at_work);
    hide(work::evaluate);
    hide(clear);
    hide(footprint_at);
    hide(bits);
    hide(ideals);
    hide(words::advance);
    epochs::lemma_peer(b, z.xs, k, front, end, g);
    let x = z.xs[g];
    let v = MatrixValues { packed: z.views[g], shared: ideals(z.seen, k) };
    let want = q((g, x.group.round));
    crate::model_proofs::satisfaction_grouped::work::lemma_effect(
        l,
        p,
        b,
        g,
        x,
        bits(z.seen, k),
        v,
        want,
        y,
    );
    crate::model_proofs::satisfaction_grouped::work_frame::lemma_frame(
        l,
        p,
        b,
        g,
        x,
        bits(z.seen, k),
        v,
        want,
        y,
    );
    let t = service(l, p, b, q, z, g)->Some_0;
    lemma_commit(b, l, p, q, s, g, z, t);
    epochs::lemma_preserved(b, z.xs, k, front, end, t.xs);
    t
}

proof fn lemma_local(
    b: Cta,
    l: &CoreLaunch,
    p: placement::Placement,
    q: Requests,
    s: Seq<int>,
    g: int,
    z: Live,
) -> (t: Live)
    requires
        execute(l, p, b, q, s) == Some(z),
        fresh(z),
        eligible(b, z.xs, g),
        !at_work(b, g, z.xs[g]),
        !(step(b, g, z.xs[g]).group.status is Fault),
        z.xs[g].group.round <= step(b, g, z.xs[g]).group.round,
    ensures
        service(l, p, b, q, z, g) == Some(t),
        execute(l, p, b, q, s.push(g)) == Some(t),
        fresh(t),
        t.xs == z.xs.update(g, step(b, g, z.xs[g])),
        t.seen == z.seen,
        t.views == if step(b, g, z.xs[g]).group.status is Retired {
            z.views
        } else {
            z.views.update(g, words::advance(b.lines, z.xs[g].group.warp, z.views[g]))
        },
{
    hide(execute);
    hide(at_work);
    hide(step);
    hide(response);
    hide(words::transfer);
    let t = service(l, p, b, q, z, g)->Some_0;
    if step(b, g, z.xs[g]).group.status is Retired {
        assert(z.views.update(g, z.views[g]) =~= z.views);
    }
    lemma_commit(b, l, p, q, s, g, z, t);
    t
}

pub(super) proof fn lemma_regular(
    b: Cta,
    l: &CoreLaunch,
    p: placement::Placement,
    q: Requests,
    s: Seq<int>,
    k: nat,
    front: int,
    g: int,
    end: Option<Option<nat>>,
    z: Live,
    w: WarpState,
) -> (t: Live)
    requires
        execute(l, p, b, q, s) == Some(z),
        fresh(z),
        epochs::frontier(b, z.xs, k, front, end),
        front <= g < b.warps,
        grouped::advances(b.lines, joint::members(b.contexts, g), z.xs[g].group, w),
    ensures
        service(l, p, b, q, z, g) == Some(t),
        execute(l, p, b, q, s.push(g)) == Some(t),
        fresh(t),
        epochs::frontier(b, t.xs, k, front, end),
        ({
            let x = z.xs[g];
            &&& t.xs == z.xs.update(
                g,
                Local {
                    group: Group { round: x.group.round + 1, warp: w, status: Status::Ready },
                    ..x
                },
            )
            &&& t.views == z.views.update(g, words::advance(b.lines, x.group.warp, z.views[g]))
            &&& t.seen == z.seen
        }),
{
    hide(execute);
    hide(service);
    hide(step);
    hide(grouped::advances);
    hide(words::advance);
    epochs::lemma_peer(b, z.xs, k, front, end, g);
    crate::model_proofs::satisfaction_grouped::barrier::lemma_work(b, g, z.xs[g], w);
    let t = lemma_local(b, l, p, q, s, g, z);
    epochs::lemma_preserved(b, z.xs, k, front, end, t.xs);
    t
}

pub(super) proof fn lemma_arrive(
    b: Cta,
    l: &CoreLaunch,
    p: placement::Placement,
    q: Requests,
    s: Seq<int>,
    k: nat,
    g: int,
    end: Option<Option<nat>>,
    z: Live,
    pc: nat,
) -> (t: Live)
    requires
        execute(l, p, b, q, s) == Some(z),
        fresh(z),
        epochs::frontier(b, z.xs, k, g, end),
        g < b.warps,
        at_barrier(b.lines, joint::members(b.contexts, g), z.xs[g].group.warp),
        pc == z.xs[g].group.warp.threads[0].pc,
        end is None || end == Some(Some(pc)),
    ensures
        service(l, p, b, q, z, g) == Some(t),
        execute(l, p, b, q, s.push(g)) == Some(t),
        fresh(t),
        epochs::frontier(b, t.xs, k, g + 1, Some(Some(pc))),
        t.xs == z.xs.update(g, step(b, g, z.xs[g])),
        t.views == z.views,
        t.seen == z.seen,
        t.xs[g].group.status is Ready,
        t.xs[g].group.round == z.xs[g].group.round + 1,
        t.xs[g].visits == z.xs[g].visits.push(pc),
{
    hide(execute);
    hide(service);
    hide(step);
    lemma_selected(b, k, g, end, z);
    let w = z.xs[g].group.warp;
    crate::model_proofs::satisfaction_grouped::barrier::lemma_arrival(b, g, z.xs[g]);
    let t = lemma_local(b, l, p, q, s, g, z);
    assert(words::advance(b.lines, w, z.views[g]) =~= z.views[g]);
    assert(t.views =~= z.views);
    epochs::lemma_arrive(b, z.xs, k, g, end, t.xs[g], pc);
    t
}

pub(super) proof fn lemma_retire(
    b: Cta,
    l: &CoreLaunch,
    p: placement::Placement,
    q: Requests,
    s: Seq<int>,
    k: nat,
    g: int,
    end: Option<Option<nat>>,
    z: Live,
) -> (t: Live)
    requires
        execute(l, p, b, q, s) == Some(z),
        fresh(z),
        epochs::frontier(b, z.xs, k, g, end),
        g < b.warps,
        grouped::terminal(b.lines, joint::members(b.contexts, g), z.xs[g].group.warp),
        end is None || end == Some(None),
    ensures
        service(l, p, b, q, z, g) == Some(t),
        execute(l, p, b, q, s.push(g)) == Some(t),
        fresh(t),
        epochs::frontier(b, t.xs, k, g + 1, Some(None)),
        ({
            let x = z.xs[g];
            t.xs == z.xs.update(
                g,
                Local { group: Group { status: Status::Retired, ..x.group }, ..x },
            )
        }),
        t.views == z.views,
        t.seen == z.seen,
{
    hide(execute);
    hide(service);
    hide(step);
    hide(grouped::terminal);
    lemma_selected(b, k, g, end, z);
    crate::model_proofs::satisfaction_grouped::barrier::lemma_ret(b, g, z.xs[g]);
    let t = lemma_local(b, l, p, q, s, g, z);
    epochs::lemma_retire(b, z.xs, k, g, end, t.xs[g]);
    t
}

} // verus!
