//! Merge terminal overrides on the same isolated returns as the numeric image.
use super::*;
use crate::ideal as model;
use model::grid as union;
use verimath_model::opspec::value::{self, quantity};

pub mod complete;

verus! {

pub open spec fn local(d: Grid, t: int, row: grouped::Row, b: Inputs, g: Graph, w: Sites) -> bool {
    let r = d.run(t);
    let e = score::environment(&d.op, &d.input, row);
    let out = graph::output(e, row, g, 0);
    &&& d.ns[t] == w.store + 3
    &&& match model::ideal_after(r.lines, r.ctx, r.init, d.ns[t]) {
        Some(v) => quantity::agrees(
            expr::eval_expr(&e.op, &e.input, e.coords, Seq::empty(), &out.root),
            v.words.get(out.address(r, e)),
        ),
        None => false,
    }
}

proof fn completion(d: Grid, after: Map<int, int>) -> (words: Map<int, Cut>)
    requires
        d.covered(),
        global_effects::grid_completion(d.mem, after, d.traces()),
        forall|t: int|
            0 <= t < d.contexts.len() ==> #[trigger] model::ideal_after(
                d.run(t).lines,
                d.contexts[t],
                d.run(t).init,
                d.ns[t],
            ) is Some,
    ensures
        union::grid_ideal_completion(d.run(0).lines, d.contexts, d.run(0).init, d.ns, after, words),
{
    hide(model::ideal_after);
    hide(spec_trace_ends);
    hide(union::supplied_override);
    hide(ownership::accesses_allowed);
    hide(ownership::store_coverage);
    let r = d.run(0);
    assert forall|t: int| 0 <= t < d.contexts.len() implies #[trigger] model::ideal_after(
        r.lines,
        d.contexts[t],
        r.init,
        d.ns[t],
    ) is Some by {
        assert(model::ideal_after(d.run(t).lines, d.contexts[t], d.run(t).init, d.ns[t]) is Some);
    }
    union::lemma_grid_ideal_exists(r.lines, d.contexts, r.init, d.ns);
    let (other, words) = choose|other: Map<int, int>, words: Map<int, Cut>|
        union::grid_ideal_completion(r.lines, d.contexts, r.init, d.ns, other, words);
    global_effects::lemma_grid_completion_unique(d.mem, other, after, d.traces());
    words
}

// Agreement forces an actual entry, not a fallback decode. The relational
// union retains every such entry, even when its value equals the stored bits.
proof fn transfer(
    d: Grid,
    t: int,
    row: grouped::Row,
    b: Inputs,
    g: Graph,
    w: Sites,
    after: Map<int, int>,
    words: Map<int, Cut>,
)
    requires
        0 <= t < d.contexts.len(),
        d.contexts[t].params_u64 == d.contexts[0].params_u64,
        d.op.math.outputs@.len() == 1,
        local(d, t, row, b, g, w),
        union::grid_ideal_completion(d.run(0).lines, d.contexts, d.run(0).init, d.ns, after, words),
    ensures
        ({
            let o = d.op.math.outputs@[0];
            let p = seq![row.output];
            let a = element::at(&d.op, d.contexts[0], o.target, p);
            &&& words.get(a) is Some
            &&& quantity::agrees(
                expr::eval_expr(&d.op, &d.input, p, Seq::empty(), &o.body),
                words.get(a),
            )
        }),
{
    hide(model::ideal_after);
    hide(expr::eval_expr);
    hide(global_effects::isolated_returns);
    hide(global_effects::grid_completion);
    let r = d.run(t);
    let v = model::ideal_after(r.lines, r.ctx, r.init, d.ns[t])->Some_0;
    let a = element::at(&d.op, d.contexts[0], d.op.math.outputs@[0].target, seq![row.output]);
    assert(v.words.get(a) is Some);
    let x = v.words[a];
    assert(v.words.contains_pair(a, x));
    assert(union::supplied_override(r.lines, d.contexts, r.init, d.ns, a, x));
    assert(words.contains_pair(a, x));
}

proof fn physical(
    d: Grid,
    t: int,
    row: grouped::Row,
    b: Inputs,
    g: Graph,
    w: Sites,
    after: Map<int, int>,
)
    requires
        d.covered(),
        d.issued(t, row, b, g, 0, w),
        global_effects::grid_completion(d.mem, after, d.traces()),
    ensures
        ({
            let o = d.op.math.outputs@[0];
            let p = seq![row.output];
            let a = element::at(&d.op, d.contexts[0], o.target, p);
            let ty = expr::buffer_dtype_at(&d.op, o.target as int);
            &&& element::supported(ty)
            &&& d.contexts[0].params_u64.dom().contains(o.target)
            &&& a % element::width(ty) as int == 0
            &&& spec_bytes_initialized(after, a, element::width(ty))
            &&& ty.finite(element::load(ty, after, a))
            &&& value::reference_value_defined(
                ty,
                expr::eval_expr(&d.op, &d.input, p, Seq::empty(), &o.body),
            )
        }),
{
    hide(ownership::accesses_allowed);
    hide(ownership::store_coverage);
    hide(global_effects::grid_completion);
    hide(crate::dispatch::spec_isolated_returns);
    hide(spec_collect_trace_events);
    hide(Schedule::wired);
    hide(Fold::wired);
    hide(Tail::fetch);
    hide(Tail::reaches);
    hide(input::declared);
    hide(input_valid);
    hide(score::Graph::shape);
    hide(expr::eval_expr);
    hide(value::reference_value_defined);
    hide(value::value_within);
    hide(value::reference_finite_storable);
    hide(Storage::finite);
    hide(element::load);
    let r = d.run(t);
    let e = score::environment(&d.op, &d.input, row);
    let o = d.op.math.outputs@[0];
    graph::lemma_output(e, row, b, g, 0);
    lemma_point(0real);
    score::lemma_reference(&d.op, &d.input, 0, row, b, g, Cut::point(0real));
    ownership::lemma_cell_bounds(&d.op, &d.input, r.params, r.ctx, d.mem, o.target, e.coords);
    global_effects::lemma_isolated_permissions(
        &d.op,
        &d.input,
        r.lines,
        d.contexts,
        r.init,
        d.ns,
        t,
    );
    grid::observation::lemma_observation_params(
        &d.op,
        &d.input,
        d.contexts[0],
        r.ctx,
        after,
        d.traces(),
    );
    ownership::image::lemma_writer(
        &d.op,
        &d.input,
        r.params,
        r.ctx,
        d.mem,
        after,
        d.traces(),
        o.target,
        e.coords,
    );
    lemma_cell(d, t, row, b, g, 0, w, after);
}

pub proof fn lemma_image(
    d: Grid,
    time: i64,
    groups: int,
    b: Inputs,
    g: Graph,
    sites: Seq<Sites>,
    after: Map<int, int>,
)
    requires
        d.covered(),
        interleaved(d, time, groups, b, g, sites),
        global_effects::grid_completion(d.mem, after, d.traces()),
        forall|t: int|
            0 <= t < sites.len() ==> local(
                d,
                t,
                interleave::row(time, groups, interleave::output(&d.launch, time, t as nat)),
                b,
                g,
                #[trigger] sites[t],
            ),
    ensures
        outputs_defined(&d.op, &d.input),
        outputs_numeric_satisfied(&d.op, &d.input, &d.image(after)),
        union::grid_ideal_outputs_match(
            &d.op,
            &d.input,
            satisfaction::kernel_lines(&d.program),
            d.contexts,
            spec_initial_state_for_program(&d.program, d.mem),
            d.ns,
            after,
        ),
{
    hide(Grid::issued);
    hide(Grid::image);
    hide(global_effects::grid_completion);
    hide(crate::dispatch::spec_isolated_returns);
    hide(ownership::accesses_allowed);
    hide(ownership::store_coverage);
    hide(outputs_numeric_satisfied);
    hide(model::ideal_after);
    hide(union::grid_ideal_completion);
    hide(interleave::output);
    hide(interleave::ordinal);
    hide(buffer_shape);
    hide(expr::eval_expr);
    hide(quantity::agrees);
    hide(value::reference_value_defined);
    hide(Storage::finite);
    hide(spec_load_u32_le);
    hide(spec_load_u16_le);
    hide(spec_bytes_initialized);
    lemma_numeric(d, time, groups, b, g, sites, after);
    assert forall|t: int| 0 <= t < d.contexts.len() implies #[trigger] model::ideal_after(
        d.run(t).lines,
        d.contexts[t],
        d.run(t).init,
        d.ns[t],
    ) is Some by {
        let row = interleave::row(time, groups, interleave::output(&d.launch, time, t as nat));
        assert(local(d, t, row, b, g, sites[t]));
    }
    let words = completion(d, after);
    let r = d.run(0);
    let end = ThreadState { mem: after, ..r.init };
    let v = model::IdealValues { words, ..model::empty_ideal() };
    let o = d.op.math.outputs@[0];
    let ty = expr::buffer_dtype_at(&d.op, o.target as int);
    let sh = buffer_shape(&d.op, &d.input, o.target as int);
    let first = interleave::row(time, groups, interleave::output(&d.launch, time, 0));
    physical(d, 0, first, b, g, sites[0], after);
    assert forall|p: Shape| #[trigger] inside(sh, p) implies {
        let reference = expr::eval_expr(&d.op, &d.input, p, Seq::empty(), &o.body);
        &&& p.len() == 1
        &&& value::reference_value_defined(ty, reference)
        &&& quantity::agrees(
            reference,
            model::ideal_cell(end, v, ty, element::at(&d.op, d.contexts[0], o.target, p)),
        )
    } by {
        let x = p[0];
        assert(p =~= seq![x]);
        assert(0 <= x < 4 * time * 128);
        interleave::lemma_output_thread(&d.launch, time, groups, x);
        let row = interleave::row(time, groups, x);
        let t = interleave::ordinal(row) as int;
        assert(d.issued(t, row, b, g, 0, sites[t]));
        physical(d, t, row, b, g, sites[t], after);
        transfer(d, t, row, b, g, sites[t], after, words);
        let a = element::at(&d.op, d.contexts[0], o.target, p);
        assert(model::ideal_cell(end, v, ty, a) == words.get(a));
    }
    assert(positive(sh)) by {
        reveal(interleave::launch);
    }
    assert(outputs_defined(&d.op, &d.input));
    assert(model::ideal_image_matches(&d.op, &d.input, d.contexts[0], end, v));
    union::lemma_grid_ideal_comparison(
        &d.op,
        &d.input,
        r.lines,
        d.contexts,
        r.init,
        d.ns,
        after,
        words,
    );
}

} // verus!
