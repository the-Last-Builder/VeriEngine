//! Lift local terminal traces through the CTA-independent grid merge.
use super::grid::*;
use crate::model_proofs::interference::*;
use crate::model_proofs::operational::prefix::*;
use crate::tiled::cta_family::*;

verus! {

pub proof fn disjoint(g: Grid, x: Cell, y: Cell)
    requires
        g.wf(),
        g.cell(x),
        g.cell(y),
        x != y,
    ensures
        g.addr(x) + element::width(g.dtype(x)) <= g.addr(y) || g.addr(y) + element::width(
            g.dtype(y),
        ) <= g.addr(x),
        g.addr(x) != g.addr(y),
{
    reveal(Grid::wf);
    lemma_binding_cells_disjoint(&g.s, &g.l, &g.inp, g.base, g.mem, x.b, x.pos, y.b, y.pos);
    assert(element::transferable(buffer_dtype_at(&g.s, x.b as int)));
    assert(element::transferable(buffer_dtype_at(&g.s, y.b as int)));
}

pub proof fn access(g: Grid, rs: Seq<Trace>, t: int, i: int) -> (x: Cell)
    requires
        g.wf(),
        g.complete(rs),
        occurrence(events(rs), t, i),
    ensures
        g.at(events(rs)[t][i], x),
        events(rs)[t][i].is_write ==> g.writes(t, x),
        !events(rs)[t][i].is_write ==> g.input(x),
        gen_grid::permitted_at(&g.s, &g.inp, g.ctxs()[t], events(rs)[t][i], x.b, x.pos),
{
    reveal(Grid::wf);
    reveal(Grid::finished);
    reveal(Grid::summary);
    let e = rs[t].ev[i];
    assert(g.finished(t, rs[t]));
    let x = choose|x: Cell|
        g.at(e, x) && if e.is_write {
            g.writes(t, x)
        } else {
            g.input(x)
        };
    assert(g.ctxs()[t].params_u64 == g.base.params_u64);
    assert(element::transferable(buffer_dtype_at(&g.s, x.b as int)));
    x
}

pub proof fn writer(g: Grid, rs: Seq<Trace>, x: Cell) -> (i: int)
    requires
        g.wf(),
        g.complete(rs),
        g.output(x),
    ensures
        ({
            let t = (g.owner)(x.b, x.pos);
            &&& occurrence(events(rs), t, i)
            &&& events(rs)[t][i].is_write && g.at(events(rs)[t][i], x)
            &&& g.value(x, spec_load_u32_le(rs[t].st.mem, g.addr(x)), rs[t].iv.words.get(g.addr(x)))
        }),
{
    reveal(Grid::wf);
    reveal(Grid::finished);
    reveal(Grid::summary);
    let t = (g.owner)(x.b, x.pos);
    assert(g.writes(t, x));
    assert(g.finished(t, rs[t]));
    let ev = rs[t].ev;
    choose|i: int| 0 <= i < ev.len() && (#[trigger] ev[i]).is_write && g.at(ev[i], x)
}

pub proof fn conflict(g: Grid, rs: Seq<Trace>)
    requires
        g.wf(),
        g.complete(rs),
    ensures
        conflict_free(events(rs)),
{
    let es = events(rs);
    assert forall|t: int, i: int, u: int, j: int|
        occurrence(es, t, i) && occurrence(es, u, j) && t != u implies !conflicts(
        #[trigger] es[t][i],
        #[trigger] es[u][j],
    ) by {
        let x = access(g, rs, t, i);
        let y = access(g, rs, u, j);
        if x != y {
            disjoint(g, x, y);
        }
    }
}

pub proof fn complete_traces(g: Grid, rs: Seq<Trace>)
    requires
        g.wf(),
        g.complete(rs),
    ensures
        ({
            let ns = lengths(rs);
            &&& g.traces(ns) == events(rs)
            &&& isolated_returns(g.lines(), g.ctxs(), g.init(), ns)
            &&& defined_folds(g.lines(), g.ctxs(), g.init(), ns)
            &&& forall|t: int|
                0 <= t < g.ctxs().len() ==> {
                    let z = #[trigger] rs[t];
                    &&& spec_trace_state_after(g.lines(), g.ctxs()[t], g.init(), ns[t]) == z.st
                    &&& ideal_after(g.lines(), g.ctxs()[t], g.init(), ns[t]) == Some(z.iv)
                }
            &&& forall|t: int|
                0 <= t < g.ctxs().len() ==> gen_grid::accesses_allowed(
                    &g.s,
                    &g.inp,
                    #[trigger] g.ctxs()[t],
                    spec_collect_trace_events(g.lines(), g.ctxs()[t], g.init(), ns[t]),
                )
        }),
{
    reveal(Grid::wf);
    reveal(Grid::finished);
    reveal(Grid::summary);
    reveal(online_trace_at);
    let ns = lengths(rs);
    let cs = g.ctxs();
    let ls = g.lines();
    let init = g.init();
    assert forall|t: int| 0 <= t < cs.len() implies {
        let z = #[trigger] rs[t];
        &&& spec_trace_state_after(ls, cs[t], init, ns[t]) == z.st
        &&& ideal_after(ls, cs[t], init, ns[t]) == Some(z.iv)
        &&& spec_trace_ends(ls, cs[t], init, ns[t], StepOutcome::Terminated(z.st))
        &&& spec_collect_trace_events(ls, cs[t], init, ns[t]) == z.ev
    } by {
        assert(g.finished(t, rs[t]));
        lemma_terminate_prefix(ls, cs[t], init, rs[t].k, rs[t].st);
    }
    assert(events(rs) =~= g.traces(ns));
    assert forall|t: int| 0 <= t < cs.len() implies gen_grid::accesses_allowed(
        &g.s,
        &g.inp,
        #[trigger] cs[t],
        spec_collect_trace_events(ls, cs[t], init, ns[t]),
    ) by {
        let ev = events(rs)[t];
        assert(ev == spec_collect_trace_events(ls, cs[t], init, ns[t]));
        assert forall|i: int| 0 <= i < ev.len() implies exists|b: u32, p: Shape|
            gen_grid::permitted_at(&g.s, &g.inp, cs[t], #[trigger] ev[i], b, p) by {
            let x = access(g, rs, t, i);
            assert(gen_grid::permitted_at(&g.s, &g.inp, cs[t], ev[i], x.b, x.pos));
        }
    }
    assert forall|t: nat| t < cs.len() implies spec_trace_ends(
        ls,
        cs[t as int],
        init,
        #[trigger] ns[t as int],
        StepOutcome::Terminated(spec_trace_state_after(ls, cs[t as int], init, ns[t as int])),
    ) by {
        assert(rs[t as int].k == ns[t as int]);
    }
}

pub proof fn coverage(g: Grid, rs: Seq<Trace>)
    requires
        g.wf(),
        g.complete(rs),
    ensures
        gen_grid::store_coverage(&g.s, &g.inp, g.ctxs()[0], grid_events(events(rs))),
{
    reveal(Grid::wf);
    let es = events(rs);
    let ev = grid_events(es);
    let ctx = g.ctxs()[0];
    assert(ctx.params_u64 == g.base.params_u64);
    assert forall|b: u32, p: Shape| #[trigger]
        gen_grid::cell(&g.s, &g.inp, b, p) && !protected_location(&g.s, b as int, p) implies exists|
        i: int,
    |
        0 <= i < ev.len() && (#[trigger] ev[i]).is_write && gen_grid::event_at(
            &g.s,
            &g.inp,
            ctx,
            ev[i],
            b,
            p,
        ) by {
        let x = Cell { b, pos: p };
        assert(element::transferable(buffer_dtype_at(&g.s, b as int)));
        let i = writer(g, rs, x);
        let t = (g.owner)(b, p);
        lemma_grid_index(es, t, i);
        let k = grid_index(es, t, i);
        assert(gen_grid::event_at(&g.s, &g.inp, ctx, ev[k], b, p));
    }
    assert forall|i: int, j: int|
        0 <= i < j < ev.len() && (#[trigger] ev[i]).is_write && (
        #[trigger] ev[j]).is_write implies ev[i].addr != ev[j].addr by {
        lemma_grid_origin(es, i);
        lemma_grid_origin(es, j);
        let (t, m) = grid_origin(es, i);
        let (u, n) = grid_origin(es, j);
        let x = access(g, rs, t, m);
        let y = access(g, rs, u, n);
        if x != y {
            disjoint(g, x, y);
        } else {
            reveal(Grid::finished);
            reveal(Grid::summary);
            assert(t == u && m < n);
            assert(g.finished(t, rs[t]));
            assert(rs[t].ev[m].addr != rs[t].ev[n].addr);
        }
    }
}

} // verus!
