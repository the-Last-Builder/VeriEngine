//! Specialize the row allowance to the original per-key loads and actual
//! F32 definitions. No normalized output or destination address is needed.
use super::*;
use crate::effects;
use operand::{
    live::{trace, weight},
    product::{weights::contribution::precision, Definition},
};
use verimath_model::opspec::semantics::*;

verus! {

proof fn charge(
    r: Run,
    e: weighted::Environment,
    row: grouped::Row,
    b: Inputs,
    s: Schedule,
    f: Fold,
    x: Shift,
    j: int,
    y: Cut,
)
    requires
        r.bound(e),
        input::declared(e, values(row, b)),
        s.ready(r, e, row, b, x),
        0 <= j < row.time,
        f.rows(r).len() == f.steps(r).len() == row.time,
        issued(r, e, row, b, s, f, x, j, y),
    ensures
        ({
            let step = f.steps(r)[j];
            let xs = b.samples(e, row);
            let w = Storage::F32.decode(step.weight);
            &&& step.half is None
            &&& abs(Storage::F32.decode(step.value)) <= 1real
            &&& 0real <= w <= 129real / 128real
            &&& xs.active[j] ==> Cut::point(w).sub(xs.term(j, center(x)).mass).abs().le(
                Cut::point(w / 256real + 1real / 1048576real),
            )
        }),
{
    hide(Shift::ready);
    hide(Schedule::ready);
    hide(Schedule::observed);
    hide(weight::update);
    hide(weight::error::accounts);
    hide(trace::clear);
    hide(Definition::reaches);
    hide(Definition::word);
    hide(spec_step_mem_event);
    hide(spec_trace_state_after);
    hide(spec_next_state);
    hide(execution::steps);
    hide(input_valid);
    hide(cvt_f32_bf16);
    precision::lemma_precision(r, e, row, b, s, f, x, j, y);
    let v = values(row, b);
    let d = row.position(j);
    let u = f.steps(r)[j];
    let c = input::cell(v, d);
    assert(r.fetched(e, f.loads[j], u.value, c));
    assert(effects::f32_cell(&e.op, &e.input, c.buf, seq![c.index]));
    input::range(e, v, d);
    lemma_widen_value(v.bits(e, d));
    assert(u.value == v.bits(e, d) * 65536);
}

pub(super) proof fn allowance(
    r: Run,
    e: weighted::Environment,
    row: grouped::Row,
    b: Inputs,
    s: Schedule,
    f: Fold,
    x: Shift,
    winner: int,
    tail: Tail,
    tolerance: Cut,
)
    requires
        r.bound(e),
        row.time <= 384,
        input::declared(e, values(row, b)),
        s.ready(r, e, row, b, x),
        f.rows(r).len() == f.steps(r).len() == row.time,
        tolerance.wf(),
        Cut::point(49real / 1000real).le(tolerance),
        center(x).wf(),
        ({
            let n = row.time as int;
            let xs = b.samples(e, row);
            let exact = xs.fold(0, n, Cut::point(0real));
            let y = exact.numerator.div(exact.mass);
            &&& 0 <= winner < n && f.steps(r)[winner].weight == 0x3f800000
            &&& ordered(r.ctx.target_arch, f.steps(r), xs, 0, n)
            &&& xs.has_active(0, n)
            &&& forall|j: int| 0 <= j < n ==> #[trigger] issued(r, e, row, b, s, f, x, j, y)
        }),
    ensures
        ({
            let steps = f.steps(r);
            let n = row.time as int;
            let p = at(steps, n);
            let exact = b.samples(e, row).fold(0, n, Cut::point(0real));
            let y = exact.numerator.div(exact.mass);
            let arch = r.ctx.target_arch;
            &&& history::bounded(steps)
            &&& 63real / 64real <= Storage::F32.decode(p.mass) <= 512real
            &&& signed(steps, n, y).abs().le(Cut::point(Storage::F32.decode(p.mass) / 25real))
            &&& exact.normalized() == Some(y)
            &&& y.abs().le(Cut::point(1real))
            &&& tail.in_range(arch, p)
            &&& output::store::budget(arch, steps, y, tail.inherited(arch, p, tolerance))
        }),
{
    hide(issued);
    hide(Run::bound);
    hide(input::declared);
    hide(Schedule::ready);
    hide(ordered);
    hide(Fold::steps);
    hide(signed);
    hide(output::store::budget);
    hide(Tail::in_range);
    hide(Tail::inherited);
    hide(Cut::wf);
    hide(Cut::le);
    hide(Cut::sub);
    hide(Samples::term);
    hide(Samples::fold);
    hide(Samples::has_active);
    hide(Inputs::samples);
    hide(Fold::rows);
    let n = row.time as int;
    let steps = f.steps(r);
    let xs = b.samples(e, row);
    let exact = xs.fold(0, n, Cut::point(0real));
    let y = exact.numerator.div(exact.mass);
    let arch = r.ctx.target_arch;
    assert forall|j: int| 0 <= j < n implies {
        let u = #[trigger] steps[j];
        let w = Storage::F32.decode(u.weight);
        &&& u.half is None
        &&& abs(Storage::F32.decode(u.value)) <= 1real
        &&& w <= 129real / 128real
        &&& xs.active[j] ==> Cut::point(w).sub(xs.term(j, center(x)).mass).abs().le(
            Cut::point(w / 256real + 1real / 1048576real),
        )
    } by {
        charge(r, e, row, b, s, f, x, j, y);
    }
    assert(history::bounded(steps));
    assert(steps[winner].weight == 0x3f800000);
    output::store::precision::row::lemma_tail(arch, steps, xs, n, center(x), y, tail, tolerance);
}

} // verus!
