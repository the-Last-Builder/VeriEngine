//! Bind one CTA's bounded register streams and physical row table to every
//! extension of the service prefix. No future instruction is an input.
use super::{
    fragments::shared::Key,
    operand_rows::coverage as rows,
    retirement::proxy::{streams::Streams, table::Table, Error, Release},
    witness::Invocation,
    *,
};
use crate::model_proofs::satisfaction_realization::timeline_extension::*;
use verikernel_model::{
    launch::placement::Placement,
    satisfaction::grouped::{
        barrier::Cta,
        publication::{Access, Issue},
        realization::{
            self,
            dispatch::{
                self, run,
                timeline::{self, extension::*, *},
            },
        },
    },
    warp::retirement::{proxy::*, *},
};

mod convergence;
pub(super) mod selection;
pub(super) mod service;

verus! {

pub(super) struct Monitor {
    streams: Streams,
    table: Table,
    decisions: convergence::Decisions,
}

pub(super) open spec fn aligned_positions(ss: &Streams, b: Cta, r: run::Trace) -> bool {
    &&& ss.view().len() == r.live.xs.len() == histories(b, r).len()
    &&& forall|h: int|
        0 <= h < r.live.xs.len() ==> {
            let (w, i, e) = #[trigger] ss.position(h);
            &&& w == h && i == histories(b, r)[h].ops.len() && e == r.live.xs[h].visits.len()
        }
}

impl Monitor {
    pub(super) closed spec fn same_decisions(&self, other: &Self) -> bool {
        self.decisions == other.decisions
    }

    pub(super) closed spec fn sized(&self, n: int) -> bool {
        self.decisions.valid(n)
    }

    pub(super) closed spec fn bound(
        &self,
        l: &CoreLaunch,
        p: Placement,
        b: Cta,
        r: run::Trace,
    ) -> bool {
        self.memory(l, p, b, r) && self.decisions.tracks(b, r)
    }

    pub(super) closed spec fn memory(
        &self,
        l: &CoreLaunch,
        p: Placement,
        b: Cta,
        r: run::Trace,
    ) -> bool {
        &&& dispatch::coherent(r.live) && stamped(b, r)
        &&& aligned_positions(&self.streams, b, r)
        &&& forall|hs: Seq<History>| #[trigger]
            extends(histories(b, r), hs) ==> {
                &&& self.streams.represents(hs)
                &&& rows::covered(l, p, &self.table, hs, histories(b, r))
            }
    }

    pub(super) open spec fn follows(
        &self,
        k: &Prepared,
        c: int,
        done: Seq<int>,
        x: Invocation,
    ) -> bool {
        let b = x.block(k, c);
        let t = realization::trace(&k.launch, x.place, b, x.requests, done);
        t is Some && self.bound(&k.launch, x.place, b, t->Some_0)
    }

    pub(super) fn new(n: usize) -> (out: Option<Self>)
        ensures
            out is Some ==> out->Some_0.sized(n as int),
            out is Some ==> forall|l: &CoreLaunch, p: Placement, b: Cta|
                b.warps == n ==> #[trigger] out->Some_0.bound(
                    l,
                    p,
                    b,
                    run::empty(realization::initial(b)),
                ),
    {
        let ss = Streams::new(n)?;
        let table = Table::empty();
        let decisions = convergence::Decisions::new(n);
        let m = Monitor { streams: ss, table, decisions };
        proof {
            assert forall|l: &CoreLaunch, p: Placement, b: Cta|
                b.warps == n implies #[trigger] m.bound(
                l,
                p,
                b,
                run::empty(realization::initial(b)),
            ) by {
                let z = realization::initial(b);
                let r = run::empty(z);
                crate::model_proofs::satisfaction_realization::timeline::lemma_start(b, z);
                assert(z.seen == Map::<Issue, Access>::empty());
                assert(aligned_positions(&ss, b, r));
                let ps = histories(b, r);
                assert forall|a: u32, s: Site| !#[trigger] attempted(ps, a, s) by {
                    if s.warp < n {
                        assert(ps[s.warp as int] == blank());
                    }
                }
                assert forall|hs: Seq<History>| #[trigger] extends(ps, hs) implies ss.represents(hs)
                    && rows::covered(l, p, &table, hs, ps) by {
                    rows::lemma_empty(l, p, &table, hs, ps);
                }
            }
        }
        Some(m)
    }

    /// Close the generation even when no row was touched in this sweep.
    pub(super) fn release(&mut self, epoch: usize, pc: usize) -> (out: Result<(), Error>)
        ensures
            out is Ok ==> forall|n: int| #[trigger] old(self).sized(n) ==> final(self).sized(n),
            out is Ok ==> forall|l: &CoreLaunch, p: Placement, b: Cta, r: run::Trace| #[trigger]
                old(self).bound(l, p, b, r) ==> final(self).bound(l, p, b, r),
    {
        hide(stamped);
        hide(dispatch::coherent);
        hide(aligned_positions);
        let ss = self.streams.as_slice();
        let Some(cut) = Release::check(ss, epoch, pc) else { return Err(Error::Position) };
        let ghost before = *self;
        self.table.close(&cut)?;
        proof {
            assert forall|l: &CoreLaunch, p: Placement, b: Cta, r: run::Trace| #[trigger]
                before.bound(l, p, b, r) implies self.bound(l, p, b, r) by {
                let ps = histories(b, r);
                assert forall|hs: Seq<History>| #[trigger]
                    extends(ps, hs) implies self.streams.represents(hs) && rows::covered(
                    l,
                    p,
                    &self.table,
                    hs,
                    ps,
                ) by {
                    assert(before.streams.represents(hs));
                    assert(cut.represents(hs));
                    assert forall|past: spec_fn(Key) -> Seq<Site>, active: Set<Key>| #[trigger]
                        before.table.represents(
                            hs,
                            rows::row_map(l, p),
                            past,
                            active,
                        ) implies self.table.represents(
                        hs,
                        rows::row_map(l, p),
                        past,
                        Set::empty(),
                    ) by {}
                    rows::lemma_close(l, p, &before.table, &self.table, hs, ps);
                }
            }
        }
        Ok(())
    }

    pub(super) closed spec fn consensus(&self) -> bool {
        forall|b: Cta, r: run::Trace| #[trigger]
            self.decisions.tracks(b, r) ==> participation::aligned_guards(b, r)
    }

    pub(super) fn consistent(&self, Ghost(n): Ghost<int>) -> (ok: bool)
        requires
            self.sized(n),
        ensures
            ok ==> self.consensus(),
    {
        self.decisions.consistent(Ghost(n))
    }

    pub(super) fn drained(&self) -> (ok: bool)
        ensures
            ok ==> forall|l: &CoreLaunch, p: Placement, b: Cta, r: run::Trace| #[trigger]
                self.bound(l, p, b, r) ==> timeline::memory_ordered(b, r),
    {
        hide(stamped);
        hide(dispatch::coherent);
        if !self.streams.drained() {
            return false;
        }
        proof {
            assert forall|l: &CoreLaunch, p: Placement, b: Cta, r: run::Trace| #[trigger]
                self.bound(l, p, b, r) implies timeline::memory_ordered(b, r) by {
                let hs = histories(b, r);
                lemma_self(b, r);
                assert(self.streams.represents(hs));
                assert forall|h: int| 0 <= h < hs.len() implies {
                    let ops = (#[trigger] hs[h]).ops;
                    &&& register_order(ops)
                    &&& forall|j: int| #[trigger] issued(ops, j) ==> guaranteed(ops, j)
                } by {
                    assert(self.streams.position(h).1 == hs[h].ops.len());
                }
                rows::lemma_ordered(l, p, &self.table, hs);
            }
        }
        true
    }
}

/// Empty replay attaches to the unique initial physical trace for each
/// invocation. No invocation or completion is assumed to exist.
pub(super) proof fn lemma_start(
    k: &Prepared,
    c: int,
    ws: Seq<banks::Warp>,
    shared: &fragments::shared::Shared,
    m: &Monitor,
)
    requires
        witness::running(k, c, ws, shared, 0, 0, None, Seq::empty()),
        forall|l: &CoreLaunch, p: Placement, b: Cta|
            b.warps == ws.len() ==> #[trigger] m.bound(
                l,
                p,
                b,
                run::empty(realization::initial(b)),
            ),
    ensures
        forall|x: Invocation| x.valid(k) ==> #[trigger] m.follows(k, c, Seq::empty(), x),
{
    hide(Invocation::valid);
    hide(witness::projected);
    hide(witness::positioned);
    hide(Monitor::bound);
    hide(realization::initial);
    hide(fragments::shared::events::represents);
    hide(verikernel_model::satisfaction::grouped::barrier::fixed);
    assert forall|x: Invocation| x.valid(k) implies #[trigger] m.follows(k, c, Seq::empty(), x) by {
        let b = x.block(k, c);
        assert(witness::reached(k, c, ws, shared, 0, 0, None, Seq::empty(), x));
        assert(b.warps == ws.len());
        assert(realization::trace(&k.launch, x.place, b, x.requests, Seq::empty()) == Some(
            run::empty(realization::initial(b)),
        ));
    }
}

pub(super) open spec fn safe(k: &Prepared, c: int, done: Seq<int>, x: Invocation) -> bool {
    let b = x.block(k, c);
    let log = realization::trace(&k.launch, x.place, b, x.requests, done);
    needs_monitor(b.lines) ==> log is Some && timeline::ordered(b, log->Some_0)
}

pub(super) proof fn lemma_finish(k: &Prepared, c: int, done: Seq<int>, m: Option<Monitor>)
    requires
        k.module.lines@ == kernel_lines(&k.program),
        m is Some <==> needs_monitor(k.module.lines@),
        m is Some ==> forall|x: Invocation|
            x.valid(k) ==> #[trigger] m->Some_0.follows(k, c, done, x),
        m is Some ==> m->Some_0.consensus(),
        m is Some ==> forall|l: &CoreLaunch, p: Placement, b: Cta, r: run::Trace| #[trigger]
            m->Some_0.bound(l, p, b, r) ==> timeline::memory_ordered(b, r),
    ensures
        forall|x: Invocation| x.valid(k) ==> #[trigger] safe(k, c, done, x),
{
    hide(Invocation::valid);
    hide(Monitor::memory);
    hide(kernel_lines);
    hide(needs_monitor);
    hide(timeline::memory_ordered);
    hide(participation::aligned_guards);
    hide(realization::trace);
    assert forall|x: Invocation| x.valid(k) implies #[trigger] safe(k, c, done, x) by {
        let b = x.block(k, c);
        assert(b.lines == k.module.lines@);
        if m is Some {
            assert(m->Some_0.follows(k, c, done, x));
        }
    }
}

} // verus!
