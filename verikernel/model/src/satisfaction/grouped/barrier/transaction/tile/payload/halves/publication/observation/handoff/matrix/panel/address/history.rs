//! Recover the reader's local edges from the dispatch log. A joint selection
//! can extend the log, but none of its members can be an arithmetic fetch.
use super::*;
use crate::launch::CoreLaunch;
use crate::satisfaction::grouped::barrier::warpgroup;

verus! {

proof fn lemma_selected(
    l: &CoreLaunch,
    p: placement::Placement,
    b: barrier::Cta,
    q: realization::Requests,
    z: Live,
    g: int,
    y: Live,
    h: int,
)
    requires
        dispatch::apply(l, p, b, q, z, g) == Some(y),
        warpgroup::ready(b, z.xs, g),
        0 <= h < z.xs.len(),
        g <= h < g + warpgroup::width(b, z.xs, g),
        !barrier::at_work(b, h, z.xs[h]),
    ensures
        y.xs[h] == barrier::step(b, h, z.xs[h]),
        !(y.xs[h].group.status is Fault),
{
    hide(barrier::eligible);
    hide(barrier::at_work);
    hide(barrier::step);
    hide(packet::service);
    hide(realization::safe_issue);
    hide(realization::response);
    hide(rounds::words::advance);
    if warpgroup::together(b, g, z.xs[g]) {
        assert(warpgroup::together(b, h, z.xs[h]));
    }
    assert(g == h);
    assert(!packet::handles(b, g, z.xs[g]));
    assert(realization::service(l, p, b, q, z, g) == Some(y));
}

/// Count back only when the selected range contains this member. Between
/// selections its live state is the successor of the last recorded prestate.
proof fn lemma_edge(
    l: &CoreLaunch,
    p: placement::Placement,
    b: barrier::Cta,
    q: realization::Requests,
    z: Live,
    load: Load,
    n: int,
)
    requires
        dispatch::coherent(z),
        run::steps(l, p, b, q, run::empty(z), load.suffix) == Some(load.trace),
        0 <= load.warp < load.trace.paths.len(),
        1 <= n <= load.trace.paths[load.warp].len(),
        !barrier::at_work(b, load.warp, before(load, n)),
    ensures
        barrier::step(b, load.warp, before(load, n)) == before(load, n - 1),
        !(before(load, n - 1).group.status is Fault),
    decreases load.suffix.len(),
{
    hide(dispatch::apply);
    hide(dispatch::coherent);
    hide(warpgroup::ready);
    hide(warpgroup::width);
    hide(barrier::eligible);
    hide(barrier::at_work);
    hide(barrier::step);
    hide(grouped::terminal);
    hide(shared_log::clear);
    hide(shared_log::bits);
    hide(shared_log::ideals);
    let s = load.suffix;
    let h = load.warp;
    if s.len() > 0 {
        let g = s.last();
        let t = run::steps(l, p, b, q, run::empty(z), s.drop_last())->Some_0;
        let y = load.trace.live;
        run::lemma_reached(l, p, b, q, run::empty(z), s.drop_last(), t);
        dispatch::lemma_frame(l, p, b, q, t.live, g, y);
        assert(load.trace == run::record(b, t, g, y));
        assert(dispatch::member(b, t.live, g, y, h));
        let prior = Load { suffix: s.drop_last(), trace: t, ..load };
        if g <= h < g + warpgroup::width(b, t.live.xs, g) {
            assert(load.trace.paths[h] == t.paths[h].push(t.live.xs[h]));
            if n == 1 {
                lemma_selected(l, p, b, q, t.live, g, y, h);
            } else {
                lemma_edge(l, p, b, q, z, prior, n - 1);
            }
        } else {
            assert(y.xs[h] == t.live.xs[h]);
            lemma_edge(l, p, b, q, z, prior, n);
        }
    }
}

/// Only the fallthrough PC is needed to identify the next fetch. The
/// register effects are proved separately by the address round lemmas.
proof fn lemma_arithmetic(
    l: &CoreLaunch,
    p: placement::Placement,
    b: barrier::Cta,
    q: realization::Requests,
    z: Live,
    load: Load,
    n: int,
)
    requires
        dispatch::coherent(z),
        run::steps(l, p, b, q, run::empty(z), load.suffix) == Some(load.trace),
        0 <= load.warp < load.trace.paths.len(),
        1 <= n <= load.trace.paths[load.warp].len(),
        b.lines[before(load, n).group.warp.threads[0].pc as int] matches FlatPtxLine::Inst { inst }
            && (inst is AndB32 || inst is MadLoU32 || inst is AddU32),
    ensures
        barrier::step(b, load.warp, before(load, n)) == before(load, n - 1),
        before(load, n - 1).group.warp.threads[0].pc == before(load, n).group.warp.threads[0].pc
            + 1,
{
    hide(dispatch::coherent);
    hide(run::steps);
    hide(barrier::fixed);
    hide(rounds::participants);
    hide(warp::warp_ready);
    hide(spec_exec_inst);
    hide(spec_step_mem_event);
    hide(crate::ideal::ideal_step);
    hide(warp::shuffle::ideal_shuffle_step);
    let h = load.warp;
    let c = grouped::members(b.contexts, h);
    let x = before(load, n);
    let y = before(load, n - 1);
    let w = x.group.warp;
    lemma_edge(l, p, b, q, z, load, n);
    if grouped::terminal(b.lines, c, w) {
        assert(spec_step(b.lines, c[0], w.threads[0]) is Terminated);
    }
    assert(rounds::ordinary(b.lines, c, x.group.round, w, y.group.warp));
    assert(spec_step(b.lines, c[0], w.threads[0]) == StepOutcome::Next(y.group.warp.threads[0]));
}

/// The suffix stops before the load. Neither its issue nor any particular
/// successor in `load.next` is needed to recover the address computation.
pub proof fn lemma_slice(
    l: &CoreLaunch,
    p: placement::Placement,
    b: barrier::Cta,
    q: realization::Requests,
    z: Live,
    load: Load,
    base: int,
    r: Registers,
    rows: u32,
    cols: u32,
)
    requires
        dispatch::coherent(z),
        run::steps(l, p, b, q, run::empty(z), load.suffix) == Some(load.trace),
        setup(b, load, base, r, rows, cols),
    ensures
        slice(b, load, base, r, rows, cols),
{
    hide(dispatch::coherent);
    hide(run::steps);
    hide(barrier::step);
    hide(rounds::participants);
    hide(warp::warp_ready);
    lemma_arithmetic(l, p, b, q, z, load, 4);
    lemma_arithmetic(l, p, b, q, z, load, 3);
    lemma_arithmetic(l, p, b, q, z, load, 2);
    lemma_arithmetic(l, p, b, q, z, load, 1);
    assert forall|n: int| 1 <= n <= 4 implies #[trigger] barrier::step(
        b,
        load.warp,
        before(load, n),
    ) == before(load, n - 1) by {
        assert(n == 1 || n == 2 || n == 3 || n == 4);
    }
}

} // verus!
