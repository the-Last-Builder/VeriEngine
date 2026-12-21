//! Transport the first kernel's stored F32 words into the second kernel.
//! Account separately for errors in the maximum, numerator, and mass.
use super::distance::*;
use super::initial::*;
use super::intermediate::*;
use super::number::*;
use super::split_index::*;
use super::wiring::*;
use super::{ideal_graph, inputs, materialized, merge, partition, producers};

verus! {

proof fn tensor(x: Request, e: Execution, b: int)
    requires
        x.partials(e),
        0 <= b < 3,
    ensures
        (x.saved(e).init)((6 + b) as u32),
        ({
            let t = (x.next(e).tensors)(b as u32);
            &&& t.defined && t.dims == Stage::Merge.layout(b).shape(x.rows())
            &&& forall|q: Shape| #[trigger] (t.at)(q) == (e.bits)((5 + b) as u32, q)
        }),
{
    hide(well_formed);
    hide(graph_well_formed);
    hide(spec_valid);
    hide(eval_node);
    hide(eval_node_ideal);
    let sid = x.c.g.calls@[1].binding.buffers@[b];
    assert(b == 0 || b == 1 || b == 2);
    assert(sid == 6 + b);
    ideal_graph::shape_of(x, sid as int);
    producers::first(x.c, sid);
}

pub proof fn ready(x: Request, e: Execution)
    requires
        x.partials(e),
    ensures
        call_inputs_ready(&x.c.g, &x.saved(e), 1),
        input_valid(&x.c.second(), &x.next(e)),
        1 <= x.rows() <= 128,
        (x.next(e).dims)(0) == x.rows(),
{
    hide(well_formed);
    hide(graph_well_formed);
    hide(spec_valid);
    hide(eval_node);
    hide(eval_node_ideal);
    let s = &x.c.second();
    let inp = x.next(e);
    let k = Stage::Merge;
    arguments(x, 1, x.saved(e));
    let v = x.c.g.calls@[1].binding.buffers@;
    assert forall|b: int| 0 <= b < 4 && readable_buffer(s, b) implies (x.saved(e).init)(
        #[trigger] v[b],
    ) by {
        producers::field(s, k, b);
        tensor(x, e, b);
        assert(b == 0 || b == 1 || b == 2);
    }
    assert forall|b: int| 0 <= b < 4 implies #[trigger] buffer_input_ok(s, &inp, b) by {
        inputs::axes_for(s, k, inp, b);
        if b < 3 {
            tensor(x, e, b);
            let t = (inp.tensors)(b as u32);
            assert forall|q: Shape| inside(t.dims, q) implies input_bits_value_ok(
                Storage::F32,
                #[trigger] (t.at)(q),
                k.range(b),
            ) by {
                in_range(x, e, b, q);
                inputs::bounds(k, b, (t.at)(q));
            }
        }
    }
    assert(domain_assumptions(s, &inp));
}

proof fn field(x: Request, e: Execution, p: Shape, z: int, b: int)
    requires
        x.partials(e),
        x.cell(p),
        0 <= z < 2,
        0 <= b < 3,
    ensures
        near(materialized::pair(x.next(e), p).item(z, b), x.pair(p).item(z, b), error(b)),
{
    hide(well_formed);
    hide(graph_well_formed);
    hide(spec_valid);
    hide(eval_node);
    hide(eval_node_ideal);
    partition::piece(x, p, z, b);
    let q = source(p, z, b);
    tensor(x, e, b);
    arguments(x, 1, x.saved(e));
    inside_source(p, x.rows(), z, b);
    observation(x, e, b, q, x.pair(p).item(z, b));
    let w = materialized::word(x.next(e), p, z, b);
    assert(w == (e.bits)((5 + b) as u32, q));
    assert(materialized::pair(x.next(e), p).item(z, b) == pt(val(w)));
}

pub proof fn result(x: Request, e: Execution, p: Shape)
    requires
        x.partials(e),
        x.cell(p),
    ensures
        near(materialized::pair(x.next(e), p).out(), x.pair(p).out(), 1real / 32real),
{
    hide(well_formed);
    hide(graph_well_formed);
    hide(spec_valid);
    hide(eval_node);
    hide(eval_node_ideal);
    ready(x, e);
    partition::whole(x, p);
    inputs::axes_for(&x.c.second(), Stage::Merge, x.next(e), 3);
    materialized::evaluation(&x.c.second(), x.next(e), p);
    let t = materialized::pair(x.next(e), p);
    let r = x.pair(p);
    assert forall|z: int| 0 <= z < 2 implies #[trigger] t.part(z).tracks(r.part(z)) by {
        field(x, e, p, z, 0);
        field(x, e, p, z, 1);
        field(x, e, p, z, 2);
    }
    assert(t.part(0).tracks(r.part(0)));
    assert(t.part(1).tracks(r.part(1)));
    merge::stability(t, r);
}

} // verus!
