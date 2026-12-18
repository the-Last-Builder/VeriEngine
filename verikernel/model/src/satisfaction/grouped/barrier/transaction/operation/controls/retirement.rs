//! One reached, elected load and arrival. The peers' taken branch brings
//! them back to the same wait as the issuer. The exit image, not the
//! elapsed round count, agrees with staggered tests of the last byte.
use super::*;
use crate::satisfaction::grouped::{self, barrier, realization::dispatch};
use crate::warp::{self, rounds};
use publication::{
    producer,
    wait::{self, convergence, Cut},
};

verus! {

proof fn join(g: Projection, a: Fetch, q: Request, r: producer::Round, pre: Seq<Step>) -> (w: Cut)
    requires
        issued_at(g, a, q),
        producer::produce(g, a.publication.cta, fetch::live(10, 15, 8), 0, 0, seq![a.step()])
            == Some(r),
        r.live == fetch::live(11, 11, 9),
        funded(g, pre) && reached(g, pre) is Some,
    ensures
        w.ready(g),
        w == (Cut {
            cta: a.publication.cta,
            live: r.live,
            warp: 0,
            history: pre,
            index: pre.len() as int,
        }),
{
    hide(Fetch::request);
    hide(tile::request);
    hide(placement::binding);
    hide(payload::permitted);
    hide(producer::produce);
    hide(producer::peers);
    hide(spec_step);
    hide(funded);
    hide(reached);
    hide(dispatch::coherent);
    let b = a.publication.cta;
    let z = fetch::live(10, 15, 8);
    producer::lemma_produce(g, b, z, 0, 0, seq![a.step()], r);
    let w = Cut { cta: b, live: r.live, warp: 0, history: pre, index: pre.len() as int };
    let c = grouped::members(b.contexts, 0);
    assert(barrier::fixed(b) && rounds::participants(c));
    assert(c[0] == b.contexts[0]);
    lemma_int_range(4096, 4112);
    assert(spec_state_well_formed(fetch::state(11, false)));
    assert(spec_state_well_formed(fetch::state(11, true)));
    assert forall|lane: int| 0 <= lane < 32 implies (#[trigger] w.visit(lane)).waiting(g) by {
        let v = w.visit(lane);
        assert(v.pre == fetch::state(11, lane == 0));
        assert(v.ctx == c[lane]);
        assert(v.pred == pred() && v.target == target() && v.parity == parity());
        assert(resolve_target(&g.launch, g.placement, v.pre, target()) == Some(144int));
    }
    let u = r.live.xs[0].group.warp;
    assert(rounds::full(u) && warp::warp_ready(g.lines, u.threads));
    assert(pre.take(pre.len() as int) =~= pre);
    w
}

// At PC 15 the very same branch that kept the peers alive must now
// fall through. A report that advanced PC but lost the predicate would
// send the corresponding lane back to PC 11.
proof fn retire(g: Projection, w: Cut, r: wait::After)
    requires
        w.ready(g) && w.warp == 0,
        w.live.xs[0].group.warp.threads[0].pc == 11,
        g.lines.len() == 17,
        g.lines[12] == (FlatPtxLine::Inst {
            inst: KernelInst::MbarrierWaitParity {
                target: target(),
                parity: parity(),
                pred: pred(),
            },
        }),
        g.lines[14] == (FlatPtxLine::Label { id: 14 }),
        g.lines[15] == (FlatPtxLine::BranchIf { pred: pred(), negated: true, target_label: 11 }),
        g.lines[16] == FlatPtxLine::Ret && spec_find_label(g.lines, 11) == Some(11nat),
        wait::attempt(g, w, convergence::yes()) == Some(r),
    ensures
        forall|lane: int|
            0 <= lane < 32 ==> {
                let s = #[trigger] r.live.xs[0].group.warp.threads[lane];
                let c = w.cta.contexts[lane];
                let t = spec_with_pc(s, 15);
                let u = spec_with_pc(s, 16);
                &&& s.pc == 14 && spec_current_p(s, pred()) == Ok(true)
                &&& spec_step(g.lines, c, s) == StepOutcome::Next(t)
                &&& spec_step(g.lines, c, t) == StepOutcome::Next(u)
                &&& spec_step(g.lines, c, u) == StepOutcome::Terminated(u)
            },
{
    hide(dispatch::coherent);
    hide(barrier::fixed);
    hide(wait::attempt);
    hide(wait::Cut::test);
    hide(spec_exec_inst);
    hide(phase::poll);
    hide(reuse::linked);
    hide(reuse::Visit::waiting);
    hide(funded);
    hide(reached);
    let yes = convergence::yes();
    assert(yes[0] && yes.contains(true) && !yes.contains(false));
    wait::lemma_attempt(g, w, yes);
    assert(r.outcome is Release);
    let ts = r.live.xs[0].group.warp.threads;
    assert forall|lane: int| 0 <= lane < 32 implies (#[trigger] ts[lane]).pc == 14
        && spec_current_p(ts[lane], pred()) == Ok(true) by {
        assert(wait::executed(g, w, lane, true, ts[lane]));
        assert(w.visit(lane).pre.pc == 11 && w.visit(lane).pred == pred());
    }
}

pub(super) proof fn finish(g: Projection, a: Fetch, q: Request, r: producer::Round)
    requires
        issued_at(g, a, q),
        producer::produce(g, a.publication.cta, fetch::live(10, 15, 8), 0, 0, seq![a.step()])
            == Some(r),
        r.live == fetch::live(11, 11, 9),
        ({
            let h = payment::history_of(a);
            let pre = h.take(3);
            let x = reached(g, pre)->Some_0;
            &&& complete(g, h) && funded(g, pre) && reached(g, pre) == Some(x)
            &&& x.phase.debt == 1 && credit::enabled(x, payment::fragment(a, 15, 16))
        }),
{
    hide(Fetch::request);
    hide(wait::attempt);
    hide(wait::Cut::ready);
    hide(reuse::Visit::waiting);
    hide(producer::produce);
    hide(credit::enabled);
    hide(dispatch::coherent);
    hide(barrier::fixed);
    hide(history::replay);
    hide(funded);
    hide(suffix);
    let h = payment::history_of(a);
    let pre = h.take(3);
    let w = join(g, a, q, r, pre);
    let no = Seq::new(32, |_: int| false);
    let early = no.update(31, true);
    assert(early[31]);
    assert(early.contains(true));
    assert(!no.contains(true));
    if complete(g, pre) {
        let closed = lemma_close(g, pre);
        assert(closed.phase.generation == 1 && closed.phase.debt == 0);
        assert(false);
    }
    wait::lemma_attempt(g, w, early);
    assert(wait::attempt(g, w, early) is None);
    wait::lemma_attempt(g, w, no);
    let back = wait::attempt(g, w, no)->Some_0;
    assert(back.outcome is Retry);
    let retry = Cut { live: back.live, ..w };
    assert(retry.ready(g));
    let last = payment::fragment(a, 15, 16);
    assert(pre.push(Step::Complete(last)) =~= h);
    wait::controls::staggered::handoff(g, retry, last);
    let paid = convergence::paid(retry, h);
    let release = wait::attempt(g, paid, convergence::yes())->Some_0;
    assert(paid.live.xs[0].group.warp.threads[0].pc == 11);
    retire(g, paid, release);
}

} // verus!
