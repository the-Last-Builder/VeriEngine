//! Convert the first call's per-output policies to the range and precision
//! needed by the combine call. The mass is at least one before storage.
use super::distance::*;
use super::initial::*;
use super::number::*;
use super::prefix::*;
use super::wiring::*;
use super::{accuracy, estimate, inputs, reference, statistics};

use verimath_model::opspec::expr::weighted::*;

verus! {

impl Request {
    pub open spec fn partials(self, e: Execution) -> bool {
        self.valid() && run_obligations(&self.c.first(), &self.start(), &e)
    }

    pub open spec fn saved(self, e: Execution) -> GraphMem {
        apply_call_exec(&self.c.r, &self.c.g, &self.inp, 0, &self.initial(), &e)
    }

    pub open spec fn next(self, e: Execution) -> InputState {
        call_input_state(&self.c.r, &self.c.g, &self.inp, &self.saved(e), 1)
    }
}

pub open spec fn error(b: int) -> real {
    if b == 1 {
        1real / 4096real
    } else {
        4real
    }
}

pub proof fn observation(x: Request, e: Execution, b: int, q: Shape, y: Cut)
    requires
        x.partials(e),
        0 <= b < 3,
        inside(Stage::Merge.layout(b).shape(x.rows()), q),
        denotes(reference::output(&x.c.first(), x.start(), q, b), y),
    ensures
        fp((e.bits)((5 + b) as u32, q), y).tracks(error(b)),
{
    hide(well_formed);
    hide(graph_well_formed);
    hide(spec_valid);
    hide(eval_node);
    hide(eval_node_ideal);
    begin(x);
    let s = &x.c.first();
    let a = x.start();
    let k = Stage::Parts;
    let v = reference::output(s, a, q, b);
    let w = (e.bits)((5 + b) as u32, q);
    inputs::axes_for(s, k, a, 5 + b);
    assert(inside(buffer_shape(s, &a, 5 + b), q));
    assert(output_value_ok(s, &a, &e, 5 + b, q, &s.math.outputs@[b].body));
    assert(value_within(&policy(k.error(5 + b)), val(w), v));
    accuracy::policy_bound(v, y, k.error(5 + b), w);
    accuracy::precision();
    assert(two(k.error(5 + b) as int) == error(b));
}

proof fn transfer(u: Float, b: int)
    requires
        0 <= b < 3,
        u.tracks(error(b)),
        bounded(
            u.ideal,
            if b == 1 {
                13real
            } else {
                2048real
            },
        ),
        b == 2 ==> pt(256real).le(u.ideal),
    ensures
        inputs::values(Stage::Merge, b, u.bits),
{
    let a = if b == 1 {
        13real
    } else {
        2048real
    };
    let y = u.ideal;
    let w = val(u.bits);
    let d = error(b);
    estimate::enclosure(y, a);
    estimate::interval(y, w, d);
    lemma_point_order(w - d, a);
    lemma_point_order(-a, w + d);
    assert(-a - d <= w <= a + d);
    if b == 2 {
        lemma_point_order(256real, w + d);
        assert(256real <= w + d);
    }
}

pub proof fn in_range(x: Request, e: Execution, b: int, q: Shape)
    requires
        x.partials(e),
        0 <= b < 3,
        inside(Stage::Merge.layout(b).shape(x.rows()), q),
    ensures
        inputs::values(Stage::Merge, b, (e.bits)((5 + b) as u32, q)),
{
    hide(well_formed);
    hide(graph_well_formed);
    hide(spec_valid);
    hide(eval_node);
    hide(eval_node_ideal);
    begin(x);
    let s = &x.c.first();
    let a = x.start();
    let k = Stage::Parts;
    inputs::axes_for(s, k, a, 5 + b);
    reference::locate(s, k, a, 5 + b, q);
    let u = reference::slice(a, q, true);
    segment(s, k, u);
    ideal(s, k, u.row);
    statistics::component(u.row.data(), u.lo(), u.hi());
    let y = u.result(5 + b);
    assert(denotes(u.expression(s, 5 + b), y));
    observation(x, e, b, q, y);
    transfer(fp((e.bits)((5 + b) as u32, q), y), b);
}

} // verus!
