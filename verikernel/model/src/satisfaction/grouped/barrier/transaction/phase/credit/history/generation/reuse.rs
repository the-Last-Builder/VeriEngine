//! Consecutive visits to one placed object. Only the phase returned by the
//! actual lowered wait feeds the next projection. This does not supply the
//! enclosing schedule, thread continuity, or protection of a consumer's data.
use super::*;

mod controls;

verus! {

/// A projected history and the source of a retry, not its outcome. There
/// is no independent generation, object, or placement in a visit.
pub ghost struct Visit {
    pub history: Seq<Step>,
    pub ctx: ThreadContext,
    pub pre: ThreadState,
    pub target: MbarTarget,
    pub parity: ParityOperand,
    pub pred: Pred,
}

impl Visit {
    pub open spec fn waiting(self, g: Projection) -> bool {
        let s = self.pre;
        &&& wait_layout(g.lines, s.pc)
        &&& g.lines[s.pc as int + 1] == (FlatPtxLine::Inst {
            inst: KernelInst::MbarrierWaitParity {
                target: self.target,
                parity: self.parity,
                pred: self.pred,
            },
        })
        &&& self.ctx.target_arch == g.launch.target_arch
        &&& spec_state_well_formed(s) && self.pred.id < s.p.len()
        &&& resolve_target(&g.launch, g.placement, s, self.target) == Some(g.initial.address)
        &&& resolve_parity(s, self.parity) == Some((g.initial.generation % 2) as int)
    }
}

/// Index a *conclusion* relative to the anchor. Inputs below do not use
/// this formula to select any successor phase.
pub open spec fn at(g: Projection, i: nat) -> Projection {
    Projection { initial: Phase { generation: g.initial.generation + i, ..g.initial }, ..g }
}

pub open spec fn linked(g: Projection, v: Visit, next: Phase) -> bool {
    let h = v.history;
    let x = reached(g, h)->Some_0;
    let s = v.pre;
    &&& h.len() > 0 && complete(g, h) && v.waiting(g)
    &&& reached(g, h) == Some(x)
    &&& x.phase == (Phase { generation: g.initial.generation + 1, observed: false, ..g.initial })
    &&& outstanding(x.loads) == 0
    &&& forall|k: int|
        0 <= k < x.loads.len() ==> {
            let load = #[trigger] x.loads[k];
            &&& load.ticket.ordinal == k && load.ticket.address == g.initial.address
            &&& load.ticket.generation == g.initial.generation
            &&& load.due == Set::<int>::empty()
            &&& paid(h, k as nat) == (
                set_int_range(0, load.request.bytes()),
                load.request.bytes() as nat,
            )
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
        }
    &&& poll(&g.launch, g.placement, g.lines, v.ctx, s, x.phase, true) == Some(
        (next, spec_with_pc(spec_set_p(s, v.pred.id, true), s.pc + 3)),
    )
    &&& valid(next) && next.observed && next.pending == g.initial.expected && next.debt == 0
    &&& next == at(g, 1).initial
}

/// Even the last reached cut may have a service deficit. A negative try
/// remains possible after closure and does not mark that phase observed.
pub proof fn lemma_wait(g: Projection, v: Visit, i: int) -> (x: Ledger)
    requires
        v.waiting(g),
        funded(g, v.history),
        0 <= i <= v.history.len(),
        reached(g, v.history.take(i)) is Some,
    ensures
        reached(g, v.history.take(i)) == Some(x),
        waiting_for(x.phase, g.initial.generation, resolve_parity(v.pre, v.parity)->Some_0),
        poll(&g.launch, g.placement, g.lines, v.ctx, v.pre, x.phase, false) == Some(
            (x.phase, spec_set_p(v.pre, v.pred.id, false)),
        ),
        ({
            let positive = poll(&g.launch, g.placement, g.lines, v.ctx, v.pre, x.phase, true);
            &&& positive is Some <==> i == v.history.len() && complete(g, v.history)
            &&& positive is Some ==> reached(g, v.history) == Some(x) && linked(
                g,
                v,
                at(g, 1).initial,
            )
        }),
{
    hide(replay);
    hide(paid);
    hide(source);
    hide(tile::request);
    hide(suffix);
    hide(wait_layout);
    hide(resolve_target);
    hide(resolve_parity);
    hide(spec_state_well_formed);
    hide(poll);
    let h = v.history;
    let x = lemma_prefix(g, h, i);
    if i == h.len() {
        assert(h.take(i) =~= h);
    }
    let n = g.initial.generation;
    assert(x.phase.generation == n + 1 <==> i == h.len() && complete(g, h));
    lemma_poll(
        &g.launch,
        g.placement,
        g.lines,
        v.ctx,
        v.pre,
        x.phase,
        n,
        false,
        v.target,
        v.parity,
        v.pred,
    );
    lemma_poll(
        &g.launch,
        g.placement,
        g.lines,
        v.ctx,
        v.pre,
        x.phase,
        n,
        true,
        v.target,
        v.parity,
        v.pred,
    );
    if x.phase.generation == n + 1 {
        lemma_close(g, h);
        assert(linked(g, v, at(g, 1).initial));
    }
    x
}

/// Check only local inputs. The tail is required at the actual returned
/// phase *if* the positive retry has a successor. The proof must establish
/// that this branch is taken at every visit, including the last one.
pub open spec fn inputs(g: Projection, visits: Seq<Visit>) -> bool
    decreases visits.len(),
{
    if visits.len() == 0 {
        true
    } else {
        let v = visits[0];
        let x = reached(g, v.history)->Some_0;
        &&& complete(g, v.history) && v.waiting(g)
        &&& poll(&g.launch, g.placement, g.lines, v.ctx, v.pre, x.phase, true) matches Some((b, _))
            ==> inputs(Projection { initial: b, ..g }, visits.drop_first())
    }
}

proof fn lemma_link(g: Projection, visits: Seq<Visit>, i: int)
    requires
        inputs(g, visits),
        0 <= i < visits.len(),
    ensures
        linked(at(g, i as nat), visits[i], at(g, i as nat + 1).initial),
    decreases i,
{
    hide(replay);
    hide(poll);
    hide(Visit::waiting);
    hide(source);
    hide(funded);
    hide(suffix);
    let v = visits[0];
    let h = v.history;
    assert(h.take(h.len() as int) =~= h);
    lemma_wait(g, v, h.len() as int);
    assert(linked(g, v, at(g, 1).initial));
    if i > 0 {
        let tail = visits.drop_first();
        assert(inputs(at(g, 1), tail));
        lemma_link(at(g, 1), tail, i - 1);
        assert(tail[i - 1] == visits[i]);
    }
}

/// Starting at initialization, every full poll yields exactly the next
/// input phase, even after arbitrarily many wraps of the parity operand.
pub proof fn lemma_chain(g: Projection, visits: Seq<Visit>)
    requires
        valid(g.initial) && g.initial == start(g.initial.address, g.initial.expected),
        inputs(g, visits),
    ensures
        forall|i: int|
            0 <= i < visits.len() ==> linked(
                at(g, i as nat),
                #[trigger] visits[i],
                at(g, i as nat + 1).initial,
            ),
        visits.len() > 0 ==> linked(
            at(g, (visits.len() - 1) as nat),
            visits.last(),
            Phase { generation: visits.len(), ..g.initial },
        ),
{
    hide(linked);
    hide(inputs);
    assert forall|i: int| 0 <= i < visits.len() implies linked(
        at(g, i as nat),
        #[trigger] visits[i],
        at(g, i as nat + 1).initial,
    ) by {
        lemma_link(g, visits, i);
    }
    if visits.len() > 0 {
        assert(visits.last() == visits[visits.len() - 1]);
    }
}

/// Even when the same issuer reuses a load ordinal at the same address
/// and parity, a fragment cannot cross in either direction. At the closing
/// cut the phase has already advanced, but the tickets still belong to j.
pub proof fn lemma_no_replay(
    g: Projection,
    visits: Seq<Visit>,
    i: int,
    j: int,
    cut: int,
    f: Fragment,
) -> (x: Ledger)
    requires
        valid(g.initial) && g.initial == start(g.initial.address, g.initial.expected),
        inputs(g, visits),
        0 <= i < visits.len() && 0 <= j < visits.len() && i != j,
        0 <= cut <= visits[j].history.len(),
    ensures
        ({
            let old = reached(at(g, i as nat), visits[i].history)->Some_0;
            let current = at(g, j as nat);
            let h = visits[j].history;
            let new = reached(current, h)->Some_0;
            let pre = h.take(cut);
            let k = f.ticket.ordinal as int;
            &&& reached(at(g, i as nat), visits[i].history) == Some(old)
            &&& reached(current, h) == Some(new) && reached(current, pre) == Some(x)
            &&& k < old.loads.len() && k < new.loads.len() ==> {
                let a = old.loads[k].ticket;
                let b = new.loads[k].ticket;
                &&& a.address == g.initial.address && a.address == b.address
                &&& a.ordinal == k && b.ordinal == k
                &&& a.generation == i && b.generation == j && a != b
            }
            &&& (f.ticket.generation == i || (k < old.loads.len() && f.ticket
                == old.loads[k].ticket)) ==> {
                &&& !enabled(x, f) && service(x, f) is None
                &&& reached(current, pre.push(Step::Complete(f))) is None
            }
        }),
{
    hide(Visit::waiting);
    hide(source);
    hide(paid);
    hide(suffix);
    hide(poll);
    hide(issue_load);
    hide(issue::issue);
    hide(change);
    lemma_chain(g, visits);
    let current = at(g, j as nat);
    let h = visits[j].history;
    lemma_take(current, h, cut);
    let x = lemma_prefix(current, h, cut);
    if cut == h.len() {
        assert(h.take(cut) =~= h);
        if enabled(x, f) {
            assert(x.loads[f.ticket.ordinal as int].ticket.generation == j);
        }
    }
    assert(h.take(cut).push(Step::Complete(f)).drop_last() =~= h.take(cut));
    x
}

} // verus!
