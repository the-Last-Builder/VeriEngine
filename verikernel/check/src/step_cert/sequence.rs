//! Sequential realization of the certified plan. Each stage reads the store
//! obtained by applying every preceding launch in program order.
use super::flow::*;
use super::*;
use vstd::prelude::*;

verus! {

pub open spec fn prefix(p: &Plan, start: Image, n: int) -> Image
    decreases
            if n > 0 {
                n
            } else {
                0int
            },
{
    if n <= 0 {
        start
    } else {
        stage::advance(p, n - 1, prefix(p, start, n - 1))
    }
}

pub open spec fn finish(p: &Plan, start: Image) -> Image {
    prefix(p, start, p.ops.len() as int)
}

pub open spec fn legal(p: &Plan, start: Image) -> bool {
    forall|i: int| 0 <= i < p.ops.len() ==> stage::allowed(p, i, #[trigger] prefix(p, start, i))
}

pub open spec fn trace<'a>(p: &Plan<'a>, start: Image) -> frame::Trace<'a> {
    frame::Trace {
        step: p.step,
        kernels: p.kernels,
        env: p.env,
        selected: p.ops,
        inputs: Seq::new(p.ops.len(), |i: int| input(p, i, prefix(p, start, i), 0)),
        // TP kernels have no state operands. Only their combined result
        // flows into the store. One observation suffices for the frame rule.
        runs: Seq::new(p.ops.len(), |i: int| stage::runs(p, i, prefix(p, start, i))[0]),
    }
}

pub open spec fn correct(p: &Plan, i: int, m: Image) -> bool {
    let n = stage::ranks(&p.step.stages@[i]);
    &&& n > 0
    &&& forall|k: int| 0 <= k < n ==> #[trigger] stage::observed(p, i, m, k)
    &&& stage::reduced(p, i, m)
}

proof fn state(p: &Plan, start: Image, n: int)
    requires
        0 <= n <= p.ops.len(),
    ensures
        prefix(p, start, n).pages == frame::after(&trace(p, start), start.pages, n),
    decreases n,
{
    if n > 0 {
        state(p, start, n - 1);
        let t = &trace(p, start);
        assert(t.runs[n - 1] == stage::runs(p, n - 1, prefix(p, start, n - 1))[0]);
    }
}

/// This obligation on data is local to the actual stage inputs. It includes
/// numeric ranges, optional uniqueness, and a permutation for each collective.
/// All dimension, access, dispatch and geometric obligations come from Pass.
pub proof fn realize(p: &Plan, start: Image)
    requires
        scheduled(p),
        legal(p, start),
    ensures
        forall|i: int| 0 <= i < p.ops.len() ==> #[trigger] correct(p, i, prefix(p, start, i)),
        frame::valid(&trace(p, start)),
        finish(p, start).pages == frame::next(&trace(p, start), start.pages),
{
    let t = &trace(p, start);
    assert forall|i: int| 0 <= i < p.ops.len() implies #[trigger] correct(
        p,
        i,
        prefix(p, start, i),
    ) by {
        stage::run(p, i, prefix(p, start, i));
    }
    assert forall|i: int| #![trigger t.runs[i]] 0 <= i < t.runs.len() implies {
        let s = &t.selected[i].spec;
        let run = &t.runs[i];
        &&& t.inputs[i].dims == t.env
        &&& verimath_model::opspec::semantics::input_valid(s, &t.inputs[i])
        &&& verimath_model::opspec::semantics::run_obligations(s, &t.inputs[i], run)
    } by {
        let m = prefix(p, start, i);
        assert(correct(p, i, m));
        assert(stage::observed(p, i, m, 0));
        assert(t.inputs[i] == stage::inputs(p, i, m)[0]);
    }
    state(p, start, p.ops.len() as int);
}

/// The caller may replace every transient buffer at a step boundary.
/// Only persistent pages have to come from the preceding execution.
pub proof fn consecutive(
    first: &Plan,
    second: &Plan,
    start: Image,
    next: Image,
    page: Page,
    c: Seq<int>,
)
    requires
        scheduled(first),
        scheduled(second),
        legal(first, start),
        legal(second, next),
        next.pages == finish(first, start).pages,
        !second.step.writes@.contains(page),
    ensures
        (finish(second, next).pages)(page, c) == (finish(first, start).pages)(page, c),
        !first.step.writes@.contains(page) ==> (finish(second, next).pages)(page, c) == (
        start.pages)(page, c),
{
    realize(first, start);
    realize(second, next);
    frame::consecutive(&trace(first, start), &trace(second, next), start.pages, page, c);
}

/// An In or InOut binding reads the last committed bits for the
/// specific page and coordinate, even after several updates in one step.
pub proof fn read_page(p: &Plan, start: Image, i: int, j: int, page: Page, c: Seq<int>)
    requires
        scheduled(p),
        legal(p, start),
        0 <= i < p.ops.len(),
        0 <= j < p.step.stages@[i].bindings@.len(),
        p.step.stages@[i].bindings@[j].slot == page.slot,
        p.step.stages@[i].bindings@[j].page == Some(page.index),
        verimath_model::opspec::tensor::inside(dimensions(p, i, j), c),
    ensures
        frame::source(
            &trace(p, start),
            start.pages,
            i,
            page,
            c,
            verimath_model::opspec::semantics::old_bits(&trace(p, start).inputs[i], j, c),
        ),
{
    let t = &trace(p, start);
    let s = &p.ops[i].spec;
    assert(composition::selected(p.step, i, p.env, p.kernels[i]@, p.ops[i]));
    assert(verimath_model::opspec::semantics::well_formed(s));
    assert(j <= u32::MAX);
    realize(p, start);
    state(p, start, i);
    geometry(p, i, j);
    let m = prefix(p, start, i);
    assert(t.inputs[i] == input(p, i, m, 0));
    assert(verimath_model::opspec::semantics::old_bits(&t.inputs[i], j, c) == (m.pages)(page, c));
    frame::last_write(t, start.pages, i, page, c);
}

} // verus!
