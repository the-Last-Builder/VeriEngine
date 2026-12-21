//! Ideal graph evaluation has no intermediate rounding. Equality holds
//! after rescaling each partial by exp(local maximum - global maximum).
use super::initial::*;
use super::nodes::{Evaluation, Frame};
use super::split_index::*;
use super::wiring::*;
use super::{inputs, partition, producers, reference};
use verimath_check::verigraph::lemmas::*;
use verimath_model::opspec::expr::weighted::*;

verus! {

pub proof fn shape_of(x: Request, sid: int)
    requires
        x.valid(),
        5 <= sid < 9,
    ensures
        1 <= x.rows() <= 128,
        positive(slot_shape(&x.c.r, &x.c.g, &x.inp, sid)),
        slot_shape(&x.c.r, &x.c.g, &x.inp, sid) == if sid == 5 {
            Layout::Query.shape(x.rows())
        } else {
            Stage::Merge.layout(sid - 6).shape(x.rows())
        },
{
    hide(well_formed);
    hide(graph_well_formed);
    hide(spec_valid);
    hide(eval_node);
    hide(eval_node_ideal);
    assert(dim_assignment_ok(&x.c.r, &x.inp, 0));
    assert(slot_ok(x.c.g.slots@[sid], sid));
    if sid == 5 {
        Layout::Query.instantiate(x.inp.dims);
    } else {
        Stage::Merge.layout(sid - 6).instantiate(x.inp.dims);
    }
}

proof fn reads(x: Request)
    requires
        x.valid(),
    ensures
        call_ideal_inputs_ready(&x.c.g, &x.ideal(0), 0),
        call_ideal_inputs_ready(&x.c.g, &x.ideal(1), 1),
{
    hide(well_formed);
    hide(graph_well_formed);
    hide(spec_valid);
    hide(eval_node);
    hide(eval_node_ideal);
    begin(x);
    let s = x.c.second();
    let v = x.c.g.calls@[1].binding.buffers@;
    assert forall|b: int| 0 <= b < 4 && readable_buffer(&s, b) implies (x.ideal(1).init)(
        #[trigger] v[b],
    ) by {
        producers::field(&s, Stage::Merge, b);
        assert(b == 0 || b == 1 || b == 2);
        producers::first(x.c, v[b]);
    }
}

proof fn tensor(x: Request, b: u32)
    requires
        x.valid(),
        b < 3,
    ensures
        ({
            let t = (x.tensors(1))(b);
            &&& t.defined && t.dims == Stage::Merge.layout(b as int).shape(x.rows())
            &&& forall|p: Shape| #[trigger]
                (t.at)(p) == reference::output(&x.c.first(), x.start(), p, b as int)
        }),
{
    hide(well_formed);
    hide(graph_well_formed);
    hide(spec_valid);
    hide(eval_node);
    hide(eval_node_ideal);
    let c = x.c;
    let s = c.first();
    let sid = c.g.calls@[1].binding.buffers@[b as int];
    assert(b == 0 || b == 1 || b == 2);
    assert(sid == 6 + b);
    shape_of(x, sid as int);
    producers::first(c, sid);
    decoded(x);
    let t = (x.tensors(1))(b);
    let a = x.start();
    assert forall|p: Shape| #[trigger] (t.at)(p) == reference::output(&s, a, p, b as int) by {
        lemma_eval_ideal_matches_bits(
            &s,
            s.math.nodes@,
            &a,
            x.tensors(0),
            p,
            seq![],
            s.math.outputs@[b as int].body,
        );
    }
}

proof fn agree(x: Request, p: Shape)
    requires
        x.cell(p),
    ensures
        value_agrees_exact(((x.ideal(2).tensors)(5).at)(p), reference::output(&x.c.r, x.inp, p, 0)),
{
    hide(well_formed);
    hide(graph_well_formed);
    hide(spec_valid);
    hide(eval_node);
    hide(eval_node_ideal);
    partition::whole(x, p);
    producers::second(x.c, 5);
    let s = x.c.second();
    let arg = call_input_state(&x.c.r, &x.c.g, &x.inp, &x.initial(), 1);
    let e = Frame {
        arg: Evaluation { inp: arg, pos: p, locals: seq![] },
        ideal: Some(x.tensors(1)),
    };
    let r = x.pair(p);
    let u = Instance { frame: e, pair: r };
    arguments(x, 1, x.initial());
    assert forall|b: u32| b < 3 implies {
        let t = #[trigger] e.tensor(&s, b);
        &&& t.defined && t.dims == Stage::Merge.layout(b as int).shape(x.rows())
        &&& forall|z: int|
            0 <= z < 2 ==> denotes(#[trigger] (t.at)(source(p, z, b as int)), r.item(z, b as int))
    } by {
        tensor(x, b);
        let t = e.tensor(&s, b);
        assert forall|z: int| 0 <= z < 2 implies denotes(
            #[trigger] (t.at)(source(p, z, b as int)),
            r.item(z, b as int),
        ) by {
            partition::piece(x, p, z, b as int);
        }
    }
    assert(u.valid(&s));
    let result = e.eval(&s, s.math.outputs@[0].body);
    assert(denotes(result, r.out()));
    assert(((x.ideal(2).tensors)(5).at)(p) == result);
}

proof fn result(x: Request)
    requires
        x.valid(),
    ensures
        (x.ideal(2).init)(5),
        ({
            let t = (x.ideal(2).tensors)(5);
            let sh = buffer_shape(&x.c.r, &x.inp, 5);
            &&& t.defined && t.dims == sh
            &&& forall|p: Shape|
                inside(sh, p) ==> value_agrees_exact(
                    #[trigger] (t.at)(p),
                    reference::output(&x.c.r, x.inp, p, 0),
                )
        }),
{
    hide(well_formed);
    hide(graph_well_formed);
    hide(spec_valid);
    hide(eval_node);
    hide(eval_node_ideal);
    shape_of(x, 5);
    producers::second(x.c, 5);
    inputs::axes_for(&x.c.r, Stage::Reference, x.inp, 5);
    let t = (x.ideal(2).tensors)(5);
    assert forall|p: Shape| inside(t.dims, p) implies value_agrees_exact(
        #[trigger] (t.at)(p),
        reference::output(&x.c.r, x.inp, p, 0),
    ) by {
        agree(x, p);
    }
}

pub proof fn exact(c: Chain)
    requires
        c.wired(),
    ensures
        graph_ideal_satisfied(&c.r, &c.g),
{
    hide(well_formed);
    hide(graph_well_formed);
    hide(spec_valid);
    hide(eval_node);
    hide(eval_node_ideal);
    producers::external(c);
    assert forall|inp: InputState| #[trigger] input_valid(&c.r, &inp) implies {
        let x = Request { c, inp };
        let t = (x.ideal(2).tensors)(5);
        let sh = buffer_shape(&c.r, &inp, 5);
        &&& call_ideal_inputs_ready(&c.g, &x.ideal(0), 0)
        &&& call_ideal_inputs_ready(&c.g, &x.ideal(1), 1)
        &&& (x.ideal(2).init)(5)
        &&& t.defined && t.dims == sh
        &&& forall|p: Shape|
            inside(sh, p) ==> value_agrees_exact(
                #[trigger] (t.at)(p),
                reference::output(&c.r, inp, p, 0),
            )
    } by {
        let x = Request { c, inp };
        reads(x);
        result(x);
    }
}

} // verus!
