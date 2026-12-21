//! Combine per-thread ownership with the physical event order. Flattening is
//! used for event counts only. No ordering of different threads is required.
use super::*;
use crate::model_proofs::interference::*;
use vstd::set_lib::*;

verus! {

pub proof fn independent(h: Grid, r: Traces)
    requires
        r.valid(h),
    ensures
        conflict_free(r.ev),
        forall|t: int|
            0 <= t < r.ev.len() ==> g::accesses_allowed(
                &h.s,
                &h.inp,
                h.contexts()[t],
                #[trigger] r.ev[t],
            ),
{
    let ev = r.ev;
    assert forall|t: int, i: int, u: int, j: int|
        occurrence(ev, t, i) && occurrence(ev, u, j) && t != u implies !conflicts(
        #[trigger] ev[t][i],
        #[trigger] ev[u][j],
    ) by {
        assert(h.lane(t, ev[t], r.values[t]));
        assert(h.lane(u, ev[u], r.values[u]));
        if conflicts(ev[t][i], ev[u][j]) {
            let x = permit(h, t, ev[t][i]);
            let y = permit(h, u, ev[u][j]);
            separation(h, x, y);
        }
    }
    assert forall|t: int| 0 <= t < ev.len() implies g::accesses_allowed(
        &h.s,
        &h.inp,
        h.contexts()[t],
        #[trigger] ev[t],
    ) by {
        assert(h.lane(t, ev[t], r.values[t]));
        assert(h.contexts()[t].params_u64 == h.c().params_u64);
        assert forall|i: int| 0 <= i < ev[t].len() implies exists|b: u32, p: Shape|
            g::permitted_at(&h.s, &h.inp, h.contexts()[t], #[trigger] ev[t][i], b, p) by {
            let x = permit(h, t, ev[t][i]);
            assert(g::permitted_at(&h.s, &h.inp, h.contexts()[t], ev[t][i], x.b, x.p));
        }
    }
}

pub proof fn writer(h: Grid, r: Traces, x: Location, t: int, i: int)
    requires
        r.valid(h),
        h.valid(x),
        occurrence(r.ev, t, i),
        r.ev[t][i].is_write,
        h.addr(x) < r.ev[t][i].addr + r.ev[t][i].width,
        r.ev[t][i].addr < h.addr(x) + x.width(&h.s),
    ensures
        x.b == h.out(),
        h.output(x.p),
        (h.owner)(x.p) == t,
        g::event_at(&h.s, &h.inp, h.c(), r.ev[t][i], x.b, x.p),
{
    assert(h.lane(t, r.ev[t], r.values[t]));
    let y = permit(h, t, r.ev[t][i]);
    separation(h, x, y);
}

pub proof fn contribution(h: Grid, r: Traces, p: Shape) -> (pair: (int, int))
    requires
        r.valid(h),
        h.output(p),
    ensures
        ({
            let t = (h.owner)(p);
            let (i, w) = pair;
            &&& occurrence(r.ev, t, i)
            &&& h.payload(p, r.ev[t][i], w, r.values[t].words.get(h.addr(h.pos(p))))
        }),
{
    let t = (h.owner)(p);
    assert(h.lane(t, r.ev[t], r.values[t]));
    assert(h.stored(p, r.ev[t], r.values[t]));
    choose|i: int, w: int|
        0 <= i < r.ev[t].len() && h.payload(
            p,
            r.ev[t][i],
            w,
            r.values[t].words.get(h.addr(h.pos(p))),
        )
}

pub proof fn coverage(h: Grid, r: Traces)
    requires
        r.valid(h),
    ensures
        g::store_coverage(&h.s, &h.inp, h.c(), grid_events(r.ev)),
{
    let ev = r.ev;
    let es = grid_events(ev);
    assert forall|b: u32, p: Shape| #[trigger]
        g::cell(&h.s, &h.inp, b, p) && !protected_location(&h.s, b as int, p) implies exists|k: int|

        0 <= k < es.len() && #[trigger] es[k].is_write && g::event_at(
            &h.s,
            &h.inp,
            h.c(),
            es[k],
            b,
            p,
        ) by {
        if b != h.out() {
            assert(access_at(&h.s, b as int) == Some(Access::In));
        }
        let t = (h.owner)(p);
        let (i, _) = contribution(h, r, p);
        lemma_grid_index(ev, t, i);
        assert(es[grid_index(ev, t, i)].is_write);
    }
    assert forall|k: int, m: int|
        0 <= k < m < es.len() && #[trigger] es[k].is_write
            && #[trigger] es[m].is_write implies es[k].addr != es[m].addr by {
        lemma_grid_origin(ev, k);
        lemma_grid_origin(ev, m);
        let (t, i) = grid_origin(ev, k);
        let (u, j) = grid_origin(ev, m);
        assert(h.lane(t, ev[t], r.values[t]));
        assert(h.lane(u, ev[u], r.values[u]));
        let x = permit(h, t, ev[t][i]);
        if es[k].addr == es[m].addr {
            let y = permit(h, u, ev[u][j]);
            binding::bounds(&h.s, &h.l, &h.inp, h.c(), x);
            binding::bounds(&h.s, &h.l, &h.inp, h.c(), y);
            separation(h, x, y);
            assert(t == u);
            assert(i < j);
        }
    }
}

pub proof fn count(h: Grid, r: Traces, x: Location)
    requires
        r.valid(h),
    ensures
        g::write_indices(&h.s, &h.inp, h.c(), grid_events(r.ev), x.b, x.p).len() == if h.writable(
            x,
        ) {
            1nat
        } else {
            0nat
        },
{
    let es = grid_events(r.ev);
    let set = g::write_indices(&h.s, &h.inp, h.c(), es, x.b, x.p);
    coverage(h, r);
    if h.writable(x) {
        let k = choose|k: int|
            0 <= k < es.len() && #[trigger] es[k].is_write && g::event_at(
                &h.s,
                &h.inp,
                h.c(),
                es[k],
                x.b,
                x.p,
            );
        assert(set =~= set![k]);
        assert(set![k].len() == 1);
    } else {
        assert forall|k: int| !#[trigger] set.contains(k) by {
            if set.contains(k) {
                lemma_grid_origin(r.ev, k);
                let (t, i) = grid_origin(r.ev, k);
                binding::bounds(&h.s, &h.l, &h.inp, h.c(), x);
                writer(h, r, x, t, i);
            }
        }
        assert(set =~= Set::<int>::empty());
    }
}

} // verus!
