//! End-to-end numerical and write-set obligations for every pair of
//! observations satisfying the call contracts, including storage rounding.
use super::distance::*;
use super::initial::*;
use super::number::*;
use super::projection::*;
use super::wiring::*;
use super::{
    accuracy, ideal_graph, inputs, materialized, partition, producers, propagation, reference,
};

verus! {

pub proof fn result(r: Run, p: Shape)
    requires
        r.valid(),
        r.x.cell(p),
    ensures
        output_value_ok(&r.x.c.r, &r.x.inp, &r.view(), 5, p, &r.x.c.r.math.outputs@[0].body),
        near(pt(val((r.view().bits)(5, p))), r.x.pair(p).out(), 1real / 16real),
{
    hide(well_formed);
    hide(graph_well_formed);
    hide(spec_valid);
    hide(eval_node);
    hide(eval_node_ideal);
    let x = r.x;
    let s = &x.c.second();
    let a = x.next(r.a);
    let w = (r.b.bits)(3, p);
    let t = materialized::pair(a, p);
    let y = x.pair(p).out();
    let v = reference::output(&x.c.r, x.inp, p, 0);
    propagation::ready(x, r.a);
    propagation::result(x, r.a, p);
    stores(r);
    partition::whole(x, p);
    inputs::axes_for(s, Stage::Merge, a, 3);
    inputs::axes_for(&x.c.r, Stage::Reference, x.inp, 5);
    materialized::evaluation(s, a, p);
    assert(output_value_ok(s, &a, &r.b, 3, p, &s.math.outputs@[0].body));
    let u = reference::output(s, a, p, 0);
    assert(Storage::F32.finite(w) && value_within(&policy(-5i64), val(w), u));
    accuracy::policy_bound(u, t.out(), -5i64, w);
    accuracy::precision();
    chain(pt(val(w)), t.out(), y, 1real / 32real, 1real / 32real);
    accuracy::policy_bound(v, y, -4i64, w);
    lemma_point_order(1real, 2048real);
    accuracy::storable(v, y);
    assert((r.view().bits)(5, p) == w);
}

pub proof fn project(r: Run)
    requires
        r.valid(),
    ensures
        graph_final_obligations(&r.x.c.r, &r.x.c.g, &r.x.inp, &r.final_mem()),
{
    hide(well_formed);
    hide(graph_well_formed);
    hide(spec_valid);
    hide(eval_node);
    hide(eval_node_ideal);
    let x = r.x;
    let c = x.c;
    let s = &c.r;
    let m = r.final_mem();
    effects(r);
    stores(r);
    propagation::ready(x, r.a);
    inputs::axes_for(s, Stage::Reference, x.inp, 5);
    let sh = buffer_shape(s, &x.inp, 5);
    assert forall|p: Shape| #[trigger] inside(sh, p) implies output_value_ok(
        s,
        &x.inp,
        &r.view(),
        5,
        p,
        &s.math.outputs@[0].body,
    ) by {
        result(r, p);
    }
    assert(outputs_numeric_satisfied(s, &x.inp, &r.view()));
    assert forall|i: int| 0 <= i < 5 implies {
        let sl = #[trigger] c.g.slots@[i].kind;
        &&& sl == (SlotKind::ExternalIn { ref_buf: i as u32 })
        &&& {
            let id = i as u32;
            forall|p: Shape|
                inside(buffer_shape(s, &x.inp, i), p) ==> (m.writes)(id, p) == 0 && (m.tensors)(
                    id,
                ).get(p) == old_bits(&x.inp, i, p)
        }
    } by {}
}

pub proof fn satisfied(c: Chain)
    requires
        c.wired(),
    ensures
        graph_satisfied(&c.r, &c.g),
{
    hide(well_formed);
    hide(graph_well_formed);
    hide(spec_valid);
    hide(eval_node);
    hide(eval_node_ideal);
    let s = &c.r;
    let g = &c.g;
    producers::external(c);
    ideal_graph::exact(c);
    assert(graph_well_formed(s, g));
    assert(graph_external_write_multiplicity(g));
    assert(graph_ideal_satisfied(s, g));
    assert forall|inp: InputState, execs: Seq<Execution>|
        #![trigger input_valid(s, &inp), execs.len()]
        input_valid(s, &inp) && execs.len() == g.calls@.len() && (forall|k: int|
            #![trigger g.calls@[k],execs[k]]
            0 <= k < g.calls@.len() ==> {
                let mem = exec_graph_mem(s, g, &inp, execs, k);
                let a = call_input_state(s, g, &inp, &mem, k);
                call_inputs_ready(g, &mem, k) && input_valid(&g.calls@[k].spec, &a)
                    ==> run_obligations(&g.calls@[k].spec, &a, &execs[k])
            }) implies {
        &&& forall|k: int|
            #![trigger g.calls@[k]]
            0 <= k < g.calls@.len() ==> {
                let mem = exec_graph_mem(s, g, &inp, execs, k);
                let a = call_input_state(s, g, &inp, &mem, k);
                call_inputs_ready(g, &mem, k) && input_valid(&g.calls@[k].spec, &a)
            }
        &&& graph_final_obligations(
            s,
            g,
            &inp,
            &exec_graph_mem(s, g, &inp, execs, g.calls@.len() as int),
        )
    } by {
        let x = Request { c, inp };
        let r = Run { x, a: execs[0], b: execs[1] };
        begin(x);
        assert(exec_graph_mem(s, g, &inp, execs, 0) == x.initial());
        assert(x.partials(r.a));
        propagation::ready(x, r.a);
        assert(exec_graph_mem(s, g, &inp, execs, 1) == x.saved(r.a));
        assert(r.valid());
        project(r);
        assert(exec_graph_mem(s, g, &inp, execs, 2) == r.final_mem());
    }
}

} // verus!
