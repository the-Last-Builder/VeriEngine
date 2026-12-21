//! Derive the model's numerical, ideal and effect obligations on one
//! and the same completed byte image for both scalar and joint execution.
use super::*;
use crate::model_proofs::ideal_grid::*;
use crate::model_proofs::operational_state::*;
use crate::model_proofs::satisfaction_grid_memory::joint_memory::*;
use verikernel_model::ideal::grid::*;
use verikernel_model::satisfaction::grid::joint;
use verikernel_model::warp::rounds::*;

verus! {

proof fn observe(h: Grid, r: Traces, after: Map<int, int>, words: Map<int, Cut>)
    requires
        r.valid(h),
        grid_completion(h.mem, after, r.ev),
        r.supplied(words),
    ensures
        outputs_defined(&h.s, &h.inp),
        g::ideal_image_matches(
            &h.s,
            &h.inp,
            h.c(),
            ThreadState { mem: after, ..h.init() },
            IdealValues { words, ..empty_ideal() },
        ),
        run_obligations(
            &h.s,
            &h.inp,
            &g::observation(&h.s, &h.inp, h.c(), after, r.ev, Storage::F32),
        ),
        forall|p: Shape| #[trigger]
            h.valid(h.pos(p)) && (h.keep)(p) ==> image::preserved(h, after, p),
{
    hide(well_formed);
    hide(eval_expr);
    hide(value_within);
    hide(reference_value_defined);
    hide(ideal_scalar);
    let s = &h.s;
    let inp = &h.inp;
    let b = h.out();
    let d = h.dtype();
    let ex = g::observation(s, inp, h.c(), after, r.ev, Storage::F32);
    let state = ThreadState { mem: after, ..h.init() };
    let v = IdealValues { words, ..empty_ideal() };
    let sh = buffer_shape(s, inp, b as int);
    let body = &s.math.outputs@[0].body;
    assert(g::buffer_interval(s, &h.l, inp, h.c(), b));
    image::effects(h, r, after);
    assert forall|p: Shape| #[trigger] inside(sh, p) implies {
        let reference = eval_expr(s, inp, p, Seq::empty(), body);
        let a = g::cell_address(s, inp, h.c(), b, p);
        &&& reference_value_defined(d, reference)
        &&& quantity::agrees(reference, ideal_cell(state, v, d, a))
        &&& output_value_ok(s, inp, &ex, b as int, p, body)
    } by {
        image::output(h, r, after, words, p);
        let a = h.addr(h.pos(p));
        assert((ex.bits)(b, p) == element::load(d, after, a));
        assert(correct(s, inp, p, (ex.bits)(b, p), words.get(a)));
    }
    assert(outputs_defined(s, inp));
    assert(g::ideal_image_matches(s, inp, h.c(), state, v));
    assert(outputs_numeric_satisfied(s, inp, &ex));
    assert forall|p: Shape| #[trigger] h.valid(h.pos(p)) && (h.keep)(p) implies image::preserved(
        h,
        after,
        p,
    ) by {
        image::output(h, r, after, words, p);
    }
}

pub open spec fn returned(h: Grid, t: int, n: nat) -> bool {
    let c = h.contexts()[t];
    let end = spec_trace_state_after(h.lines(), c, h.init(), n);
    let iv = ideal_after(h.lines(), c, h.init(), n);
    &&& spec_trace_ends(h.lines(), c, h.init(), n, StepOutcome::Terminated(end))
    &&& iv is Some
    &&& h.lane(t, spec_collect_trace_events(h.lines(), c, h.init(), n), iv->Some_0)
}

pub open spec fn complete(h: Grid) -> bool {
    &&& outputs_defined(&h.s, &h.inp)
    &&& g::execution(&h.s, &h.p, &h.l, &h.inp, h.contexts(), h.mem)
    &&& exists|ns: Seq<nat>, after: Map<int, int>|
        {
            &&& #[trigger] g::grid_return(&h.s, &h.p, &h.inp, h.contexts(), h.mem, ns, after)
            &&& forall|p: Shape| #[trigger]
                h.valid(h.pos(p)) && (h.keep)(p) ==> image::preserved(h, after, p)
        }
}

pub open spec fn returns(h: Grid, t: int) -> bool {
    exists|n: nat| returned(h, t, n)
}

pub open spec fn local(h: Grid, ns: Seq<nat>) -> Traces {
    Traces {
        ev: isolated_traces(h.lines(), h.contexts(), h.init(), ns),
        values: Seq::new(
            h.contexts().len(),
            |t: int| ideal_after(h.lines(), h.contexts()[t], h.init(), ns[t])->Some_0,
        ),
    }
}

proof fn choose_lengths(h: Grid) -> (ns: Seq<nat>)
    requires
        h.assigned(),
        forall|t: int| 0 <= t < h.contexts().len() ==> #[trigger] returns(h, t),
    ensures
        isolated_returns(h.lines(), h.contexts(), h.init(), ns),
        defined_folds(h.lines(), h.contexts(), h.init(), ns),
        local(h, ns).valid(h),
{
    hide(Grid::lane);
    hide(spec_trace_state_after);
    hide(spec_trace_ends);
    hide(ideal_after);
    hide(spec_collect_trace_events);
    let c = h.contexts();
    let ns = Seq::new(c.len(), |t: int| choose|n: nat| returned(h, t, n));
    assert forall|t: int| 0 <= t < c.len() implies #[trigger] returned(h, t, ns[t]) by {
        assert(returns(h, t));
    }
    assert forall|t: nat| t < c.len() implies {
        let ctx = c[t as int];
        let n = #[trigger] ns[t as int];
        spec_trace_ends(
            h.lines(),
            ctx,
            h.init(),
            n,
            StepOutcome::Terminated(spec_trace_state_after(h.lines(), ctx, h.init(), n)),
        )
    } by {
        assert(returned(h, t as int, ns[t as int]));
    }
    assert forall|t: int| 0 <= t < c.len() implies #[trigger] ideal_after(
        h.lines(),
        c[t],
        h.init(),
        ns[t],
    ) is Some by {
        assert(returned(h, t, ns[t]));
    }
    assert forall|t: int| 0 <= t < c.len() implies #[trigger] h.lane(
        t,
        local(h, ns).ev[t],
        local(h, ns).values[t],
    ) by {
        assert(returned(h, t, ns[t]));
    }
    ns
}

proof fn supplies(h: Grid, ns: Seq<nat>, after: Map<int, int>, words: Map<int, Cut>)
    requires
        grid_ideal_completion(h.lines(), h.contexts(), h.init(), ns, after, words),
    ensures
        local(h, ns).supplied(words),
{
    hide(ideal_after);
    let c = h.contexts();
    let init = h.init();
    let l = h.lines();
    let r = local(h, ns);
    assert forall|a: int, z: Cut| #[trigger]
        words.contains_pair(a, z) <==> (exists|t: int|
            0 <= t < r.values.len() && (#[trigger] r.values[t]).words.contains_pair(a, z)) by {
        if words.contains_pair(a, z) {
            let t = choose|t: int|
                0 <= t < c.len() && match #[trigger] ideal_after(l, c[t], init, ns[t]) {
                    Some(v) => v.words.contains_pair(a, z),
                    None => false,
                };
            assert(r.values[t].words.contains_pair(a, z));
        } else if exists|t: int| 0 <= t < r.values.len() && r.values[t].words.contains_pair(a, z) {
            let t = choose|t: int| 0 <= t < r.values.len() && r.values[t].words.contains_pair(a, z);
            assert(ideal_after(l, c[t], init, ns[t]) == Some(r.values[t]));
            assert(supplied_override(l, c, init, ns, a, z));
        }
    }
}

pub proof fn scalar(h: Grid)
    requires
        h.assigned(),
        !needs_cta(h.lines()),
        !has_joint_site(h.lines()),
        !g::has_tma_or_mbar_site(h.lines()),
        forall|t: int| 0 <= t < h.contexts().len() ==> #[trigger] returns(h, t),
    ensures
        complete(h),
{
    hide(spec_trace_ends);
    hide(ideal_after);
    hide(spec_collect_trace_events);
    hide(returned);
    hide(Grid::lane);
    let c = h.contexts();
    let l = h.lines();
    let init = h.init();
    let ns = choose_lengths(h);
    let r = local(h, ns);
    coverage::independent(h, r);
    coverage::coverage(h, r);
    lemma_grid_ideal_exists(l, c, init, ns);
    let (after, words) = choose|after: Map<int, int>, words: Map<int, Cut>|
        grid_ideal_completion(l, c, init, ns, after, words);
    supplies(h, ns, after, words);
    observe(h, r, after, words);
    assert forall|t: int| 0 <= t < c.len() implies g::accesses_allowed(
        &h.s,
        &h.inp,
        #[trigger] c[t],
        spec_collect_trace_events(l, c[t], init, ns[t]),
    ) by {
        assert(g::accesses_allowed(&h.s, &h.inp, c[t], r.ev[t]));
    }
    assert(g::grid_return(&h.s, &h.p, &h.inp, c, h.mem, ns, after));
    reveal(g::execution);
}

#[verifier::rlimit(20)]
pub proof fn warp(h: Grid, ns: Seq<nat>, ends: Seq<WarpState>)
    requires
        h.assigned(),
        !needs_cta(h.lines()),
        has_joint_site(h.lines()),
        !g::has_tma_or_mbar_site(h.lines()),
        h.l.block[1] == 1,
        h.l.block[2] == 1,
        joint::family(h.lines(), h.contexts(), h.init(), ns, ends),
        forall|t: int|
            0 <= t < h.contexts().len() ==> h.lane(
                t,
                joint::traces(ends)[t],
                #[trigger] joint::lane_ideal(ends, t),
            ),
    ensures
        outputs_defined(&h.s, &h.inp),
        g::execution(&h.s, &h.p, &h.l, &h.inp, h.contexts(), h.mem),
{
    hide(well_formed);
    let c = h.contexts();
    let r = Traces {
        ev: joint::traces(ends),
        values: Seq::new(c.len(), |t: int| joint::lane_ideal(ends, t)),
    };
    assert(r.valid(h));
    coverage::independent(h, r);
    coverage::coverage(h, r);
    reveal(g::binding);
    lemma_initial_state_well_formed(&h.p, h.mem);
    lemma_framed(h.lines(), c, h.init(), ns, ends);
    let (after, words) = lemma_completion(h.init(), ns, ends);
    assert forall|a: int, z: Cut| #[trigger]
        words.contains_pair(a, z) <==> (exists|t: int|
            0 <= t < r.values.len() && (#[trigger] r.values[t]).words.contains_pair(a, z)) by {
        if words.contains_pair(a, z) {
            let t = choose|t: int|
                0 <= t < ends.len() * 32 && joint::lane_ideal(ends, t).words.contains_pair(a, z);
            assert(r.values[t].words.contains_pair(a, z));
        } else if exists|t: int| 0 <= t < r.values.len() && r.values[t].words.contains_pair(a, z) {
            let t = choose|t: int| 0 <= t < r.values.len() && r.values[t].words.contains_pair(a, z);
            assert(joint::lane_ideal(ends, t).words.contains_pair(a, z));
            assert(joint::supplied(ends, a, z));
        }
    }
    observe(h, r, after, words);
    assert(g::warp_completed(&h.s, &h.p, &h.inp, c, h.mem, ns, after, ends, words));
    reveal(g::execution);
}

} // verus!
