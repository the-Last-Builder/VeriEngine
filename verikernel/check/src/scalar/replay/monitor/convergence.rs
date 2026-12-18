//! Bind a stream to the reached controlling predicates of all 32 lanes.
//! An aligned issue is itself a delimiter in that stream, so agreement
//! after a later backedge cannot justify an earlier rendezvous.
use super::*;
use crate::scalar::replay::{banks::Warp, witness::Selection};
use physical::Decision;
use verikernel_model::satisfaction::grouped::barrier::warpgroup;
use verikernel_model::satisfaction::grouped::realization::dispatch::timeline::participation as physical;

mod stream;
pub(super) use stream::Decisions;

verus! {

spec fn read(a: &Warp, p: Pred, bit: bool) -> bool {
    a.lanes.len() == 32 && forall|i: int|
        0 <= i < 32 ==> address::predicate_value(&(#[trigger] a.lanes@[i]).addr, p) == Some(bit)
}

fn ballot(a: &Warp, p: Pred) -> (out: Option<bool>)
    requires
        a.lanes.len() == 32,
    ensures
        out is Some ==> read(a, p, out->Some_0),
{
    let bit = address::predicate(&a.lanes[0].addr, p)?;
    let mut i = 1usize;
    while i < 32
        invariant
            1 <= i <= 32,
            a.lanes.len() == 32,
            forall|j: int|
                0 <= j < i ==> address::predicate_value(&(#[trigger] a.lanes@[j]).addr, p) == Some(
                    bit,
                ),
        decreases 32 - i,
    {
        if address::predicate(&a.lanes[i].addr, p)? != bit {
            return None;
        }
        i += 1;
    }
    Some(bit)
}

spec fn sampled(k: &Prepared, a: &Warp, e: Option<Decision>) -> bool {
    let pc = a.pc;
    match k.module.lines@[pc as int] {
        FlatPtxLine::BranchIf { pred, .. } if guards::controls(k.module.lines@, pc as int) => {
            &&& e is Some && e->Some_0.pc == pc && e->Some_0.predicate is Some
            &&& read(a, pred, e->Some_0.predicate->Some_0)
        },
        FlatPtxLine::Inst { inst } if warpgroup::collective(inst) => e == Some(
            Decision { pc, predicate: None },
        ),
        _ => e is None,
    }
}

fn sample(k: &Prepared, a: &Warp) -> (out: Result<Option<Decision>, Stop>)
    requires
        a.lanes.len() == 32,
        a.pc < k.module.lines.len(),
        k.jumps.bound(k.module.lines@),
    ensures
        out is Ok ==> sampled(k, a, out->Ok_0),
{
    let pc = a.pc;
    match &k.module.lines[pc] {
        FlatPtxLine::BranchIf { pred, .. } if k.jumps.controls(&k.module.lines, pc) => {
            let Some(bit) = ballot(a, *pred) else { return Err(Stop::Control { pc }) };
            Ok(Some(Decision { pc, predicate: Some(bit) }))
        },
        FlatPtxLine::Inst { inst } if matches!(control::classify(inst),Some(true)) => Ok(
            Some(Decision { pc, predicate: None }),
        ),
        _ => Ok(None),
    }
}

impl Decisions {
    pub(super) closed spec fn tracks(&self, b: Cta, r: run::Trace) -> bool {
        &&& self.valid(r.paths.len() as int)
        &&& forall|h: int|
            0 <= h < r.paths.len() ==> physical::project(b.lines, #[trigger] r.paths[h]) == Some(
                self.seen(h),
            )
    }

    pub(super) closed spec fn captured(
        &self,
        k: &Prepared,
        ws: Seq<Warp>,
        g: usize,
        n: usize,
        after: &Self,
    ) -> bool {
        &&& after.valid(ws.len() as int)
        &&& exists|e: Option<Decision>| #[trigger]
            sampled(k, &ws[g as int], e) && forall|h: int|
                0 <= h < ws.len() ==> #[trigger] after.seen(h) == if g <= h < g + n && e is Some {
                    self.seen(h).push(e->Some_0)
                } else {
                    self.seen(h)
                }
    }

    pub(super) fn observe(&mut self, k: &Prepared, ws: &[Warp], g: usize, n: usize) -> (res: Result<
        (),
        Stop,
    >)
        requires
            old(self).valid(ws.len() as int),
            0 < n && g + n <= ws.len(),
            ws@[g as int].lanes.len() == 32,
            ws@[g as int].pc < k.module.lines.len(),
            k.jumps.bound(k.module.lines@),
        ensures
            res is Ok ==> old(self).captured(k, ws@, g, n, final(self)) && final(self).valid(
                ws.len() as int,
            ),
    {
        let e = sample(k, &ws[g])?;
        if let Some(d) = e {
            if !self.record(g, n, d, Ghost(ws.len() as int)) {
                return Err(Stop::Control { pc: d.pc });
            }
        }
        assert(sampled(k, &ws@[g as int], e));
        Ok(())
    }

    pub(super) fn new(n: usize) -> (out: Self)
        ensures
            out.valid(n as int),
            forall|b: Cta|
                b.warps == n ==> #[trigger] out.tracks(b, run::empty(realization::initial(b))),
    {
        let out = Self::empty(n);
        assert forall|b: Cta| b.warps == n implies #[trigger] out.tracks(
            b,
            run::empty(realization::initial(b)),
        ) by {
            let r = run::empty(realization::initial(b));
            assert forall|h: int| 0 <= h < n implies physical::project(
                b.lines,
                #[trigger] r.paths[h],
            ) == Some(out.seen(h)) by {}
        }
        out
    }

    pub(super) fn consistent(&self, Ghost(count): Ghost<int>) -> (yes: bool)
        requires
            self.valid(count),
        ensures
            yes ==> forall|b: Cta, r: run::Trace| #[trigger]
                self.tracks(b, r) ==> physical::aligned_guards(b, r),
    {
        if !self.agreed(Ghost(count)) {
            return false;
        }
        assert forall|b: Cta, r: run::Trace| #[trigger]
            self.tracks(b, r) implies physical::aligned_guards(b, r) by {
            self.lemma_length(count, r.paths.len() as int);
            assert forall|h: int| 0 <= h < r.paths.len() implies {
                let path = #[trigger] r.paths[h];
                let seen = physical::project(b.lines, path);
                &&& seen is Some
                &&& seen == physical::project(b.lines, r.paths[warpgroup::leader(h)])
            } by {
                assert(0 <= warpgroup::leader(h) < count);
                assert(self.seen(h) == self.seen(warpgroup::leader(h)));
            }
        }
        true
    }
}

proof fn lemma_sample(
    k: &Prepared,
    x: Invocation,
    c: int,
    ws: Seq<Warp>,
    s: Selection,
    h: int,
    e: Option<Decision>,
    prior: Seq<Decision>,
)
    requires
        s.b == x.block(k, c),
        s.b.lines == k.module.lines@,
        s.issued_at(&k.launch, x.place, x.requests),
        witness::projected(k, c, x, ws, s.pre.live),
        s.g <= h < s.g + s.n,
        sampled(k, &ws[s.g as int], e),
        ws[s.g as int].pc == s.pc,
    ensures
        physical::next(s.b.lines, s.pre.live.xs[h], prior) == Some(
            if e is Some {
                prior.push(e->Some_0)
            } else {
                prior
            },
        ),
{
    hide(dispatch::apply);
    hide(guards::controls);
    hide(State::represents);
    hide(kernel_lines);
    hide(physical::project);
    let i = s.g as int;
    let a = &ws[i];
    let pre = s.pre.live.xs[h];
    let ts = pre.group.warp.threads;
    assert(ts.len() == 32 && ts[0].pc == s.pc);
    if let FlatPtxLine::BranchIf { pred, .. } = s.b.lines[s.pc as int] {
        assert(!warpgroup::together(s.b, i, s.pre.live.xs[i]));
        assert(h == i);
        if guards::controls(s.b.lines, s.pc as int) {
            let bit = e->Some_0.predicate->Some_0;
            assert(read(a, pred, bit));
            assert forall|l: int| 0 <= l < 32 implies spec_current_p(#[trigger] ts[l], pred) == Ok(
                bit,
            ) by {
                let ctx = verikernel_model::satisfaction::grid::joint::members(s.b.contexts, h)[l];
                let bank = &a.lanes@[l].addr;
                assert(address::placed(&k.contract, &k.launch, x.place, bank, ctx, ts[l]));
                address::lemma_predicate(&k.contract, bank, ctx, ts[l], pred);
            }
            assert(physical::uniform(pre, pred, bit));
        }
    }
}

pub(super) proof fn lemma_selection(
    k: &Prepared,
    x: Invocation,
    c: int,
    ws: Seq<Warp>,
    s: Selection,
    before: &Decisions,
    after: &Decisions,
)
    requires
        s.b == x.block(k, c),
        s.b.lines == k.module.lines@,
        s.issued_at(&k.launch, x.place, x.requests),
        witness::projected(k, c, x, ws, s.pre.live),
        ws[s.g as int].pc == s.pc,
        s.pre.paths.len() == ws.len(),
        before.tracks(s.b, s.pre),
        before.captured(k, ws, s.g, s.n, after),
    ensures
        after.tracks(s.b, run::record(s.b, s.pre, s.g as int, s.y)),
{
    hide(dispatch::apply);
    hide(kernel_lines);
    hide(physical::next);
    hide(physical::project);
    hide(Warp::ready);
    let g = s.g as int;
    let e = choose|e: Option<Decision>| #[trigger]
        sampled(k, &ws[g], e) && forall|h: int|
            0 <= h < ws.len() ==> #[trigger] after.seen(h) == if g <= h < g + s.n && e is Some {
                before.seen(h).push(e->Some_0)
            } else {
                before.seen(h)
            };
    let r = run::record(s.b, s.pre, g, s.y);
    assert forall|h: int| 0 <= h < r.paths.len() implies physical::project(
        s.b.lines,
        #[trigger] r.paths[h],
    ) == Some(after.seen(h)) by {
        let path = s.pre.paths[h];
        assert(physical::project(s.b.lines, path) == Some(before.seen(h)));
        if g <= h < g + s.n {
            lemma_sample(k, x, c, ws, s, h, e, before.seen(h));
            assert(r.paths[h] == path.push(s.pre.live.xs[h]));
            assert(r.paths[h].drop_last() =~= path);
            reveal(physical::project);
        } else {
            assert(r.paths[h] == path);
        }
    }
}

} // verus!
