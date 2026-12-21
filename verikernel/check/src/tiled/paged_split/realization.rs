//! Construct a concrete two-call execution for every legal reference input.
//! An arbitrary satisfying pair was already handled by composition.
use super::initial::*;
use super::projection::*;
use super::wiring::*;
use super::{composition, propagation};
use crate::graph_bind::*;
use crate::model_proofs::satisfaction::core::*;
use crate::model_proofs::satisfaction_grid::grid::*;
use verikernel_format::operator::*;
use verikernel_model::effects::element::ownership as cells;
use verikernel_model::satisfaction::*;

verus! {

pub open spec fn executable(s: OpSpec) -> bool {
    exists|p: KernelProgram, l: CoreLaunch| kernel_satisfies_spec(&s, &p, &l)
}

proof fn observe(s: &OpSpec, inp: InputState) -> (e: Execution)
    requires
        executable(*s),
        input_valid(s, &inp),
    ensures
        run_obligations(s, &inp, &e),
{
    let (p, l) = choose|p: KernelProgram, l: CoreLaunch| kernel_satisfies_spec(s, &p, &l);
    let choices = |_: nat, _: nat| 0int;
    let (base, mem, ns, after) = lemma_kernel_realization(s, &p, &l, &inp, choices);
    let threads = general::grid_contexts(&l, &inp, base, choices);
    let trace = lemma_observation(s, &p, &l, &inp, threads, mem, ns, after);
    if static_abi_launch(s, &l) {
        cells::image::observation(s, &inp, threads[0], after, trace, Storage::F32)
    } else {
        general::observation(s, &inp, threads[0], after, trace, Storage::F32)
    }
}

proof fn run(x: Request) -> (r: Run)
    requires
        x.valid(),
        executable(x.c.first()),
        executable(x.c.second()),
    ensures
        r.valid(),
        r.x == x,
        graph_final_obligations(&x.c.r, &x.c.g, &x.inp, &r.final_mem()),
{
    hide(well_formed);
    hide(graph_well_formed);
    hide(spec_valid);
    hide(eval_node);
    hide(eval_node_ideal);
    begin(x);
    let a = observe(&x.c.first(), x.start());
    propagation::ready(x, a);
    let b = observe(&x.c.second(), x.next(a));
    let r = Run { x, a, b };
    composition::project(r);
    r
}

pub proof fn realizable(c: Chain, frame: Seq<u8>)
    requires
        c.wired(),
        canonical_spec(c.r, frame),
        executable(c.first()),
        executable(c.second()),
    ensures
        graph_ref_satisfied(frame, &c.g),
        graph_ref_realizable(frame, &c.g),
{
    hide(well_formed);
    hide(graph_well_formed);
    hide(spec_valid);
    hide(eval_node);
    hide(eval_node_ideal);
    composition::satisfied(c);
    reveal(graph_ref_realizable);
    reveal(graph_ref_satisfied);
    let s = &c.r;
    let g = &c.g;
    assert forall|inp: InputState| #[trigger] input_valid(s, &inp) implies exists|
        execs: Seq<Execution>,
    |
        #![trigger exec_graph_mem(s,g,&inp,execs,g.calls@.len() as int)]
        {
            &&& execs.len() == g.calls@.len()
            &&& forall|k: int|
                #![trigger g.calls@[k],execs[k]]
                0 <= k < g.calls@.len() ==> {
                    let mem = exec_graph_mem(s, g, &inp, execs, k);
                    let a = call_input_state(s, g, &inp, &mem, k);
                    &&& call_inputs_ready(g, &mem, k)
                    &&& input_valid(&g.calls@[k].spec, &a)
                    &&& run_obligations(&g.calls@[k].spec, &a, &execs[k])
                }
            &&& graph_final_obligations(
                s,
                g,
                &inp,
                &exec_graph_mem(s, g, &inp, execs, g.calls@.len() as int),
            )
        } by {
        let x = Request { c, inp };
        let r = run(x);
        let v = seq![r.a, r.b];
        begin(x);
        propagation::ready(x, r.a);
        assert(v.len() == 2 && v[0] == r.a && v[1] == r.b);
        assert(exec_graph_mem(s, g, &inp, v, 0) == x.initial());
        assert(exec_graph_mem(s, g, &inp, v, 1) == x.saved(r.a));
        assert(exec_graph_mem(s, g, &inp, v, 2) == r.final_mem());
        assert forall|k: int| #![trigger g.calls@[k],v[k]] 0 <= k < g.calls@.len() implies {
            let mem = exec_graph_mem(s, g, &inp, v, k);
            let a = call_input_state(s, g, &inp, &mem, k);
            &&& call_inputs_ready(g, &mem, k)
            &&& input_valid(&g.calls@[k].spec, &a)
            &&& run_obligations(&g.calls@[k].spec, &a, &v[k])
        } by {
            assert(k == 0 || k == 1);
        }
    }
}

} // verus!
