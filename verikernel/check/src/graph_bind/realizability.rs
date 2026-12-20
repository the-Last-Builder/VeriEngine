//! Non-vacuous end-to-end execution existence theorem for `CheckedGraph`.
use super::same_spec::*;
use super::*;
use crate::model_proofs::satisfaction::core::*;
use crate::model_proofs::satisfaction_grid::grid::*;
use verikernel_format::launch::*;
use verikernel_format::operator::*;
use verikernel_format::program::*;
use verikernel_model::effects::element::ownership as cells;
use verikernel_model::ir::KernelProgram;
use verikernel_model::launch::CoreLaunch;
use verikernel_model::satisfaction::*;
use verikernel_model::theorems::*;
use verimath_model::graph::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

/// Non-vacuous end-to-end realizability of a certified graph:
/// `ref_s` canonically encodes a reference `OpSpec` satisfied by `graph`, and for
/// every legal reference input `inp` there exists a sequence of per-call concrete
/// executions `execs` meeting every call's input readiness, input validity, and
/// `run_obligations`, whose final composed memory state satisfies
/// `graph_final_obligations` (including `effects_satisfied` and
/// `outputs_numeric_satisfied`).
#[verifier::opaque]
pub open spec fn graph_ref_realizable(ref_s: Seq<u8>, graph: &GraphSpec) -> bool {
    exists|ref_spec: OpSpec|
        #![trigger canonical_spec(ref_spec, ref_s)]
        canonical_spec(ref_spec, ref_s) && graph_satisfied(&ref_spec, graph) && forall|
            inp: InputState,
        | #[trigger]
            input_valid(&ref_spec, &inp) ==> exists|execs: Seq<Execution>|
                #![trigger exec_graph_mem(&ref_spec, graph, &inp, execs, graph.calls@.len() as int)]
                {
                    &&& execs.len() == graph.calls@.len()
                    &&& forall|k: int|
                        #![trigger graph.calls@[k], execs[k]]
                        0 <= k < graph.calls@.len() ==> {
                            let mem_k = exec_graph_mem(&ref_spec, graph, &inp, execs, k);
                            let cinp = call_input_state(&ref_spec, graph, &inp, &mem_k, k);
                            &&& call_inputs_ready(graph, &mem_k, k)
                            &&& input_valid(&graph.calls@[k].spec, &cinp)
                            &&& run_obligations(&graph.calls@[k].spec, &cinp, &execs[k])
                        }
                    &&& graph_final_obligations(
                        &ref_spec,
                        graph,
                        &inp,
                        &exec_graph_mem(&ref_spec, graph, &inp, execs, graph.calls@.len() as int),
                    )
                }
}

proof fn lemma_kernel_has_execution(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
) -> (exec: Execution)
    requires
        kernel_satisfies_spec(s, p, l),
        input_valid(s, inp),
    ensures
        run_obligations(s, inp, &exec),
{
    let choices = |_: nat, _: nat| 0int;
    let (base, mem, ns, after) = lemma_kernel_realization(s, p, l, inp, choices);
    let contexts = general::grid_contexts(l, inp, base, choices);
    let events = lemma_observation(s, p, l, inp, contexts, mem, ns, after);
    if static_abi_launch(s, l) {
        cells::image::observation(s, inp, contexts[0], after, events, Storage::F32)
    } else {
        general::observation(s, inp, contexts[0], after, events, Storage::F32)
    }
}

proof fn lemma_exec_graph_mem_prefix(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    inp: &InputState,
    execs1: Seq<Execution>,
    execs2: Seq<Execution>,
    n: int,
)
    requires
        0 <= n <= execs1.len(),
        n <= execs2.len(),
        forall|k: int| 0 <= k < n ==> execs1[k] == execs2[k],
    ensures
        exec_graph_mem(ref_spec, graph, inp, execs1, n) == exec_graph_mem(
            ref_spec,
            graph,
            inp,
            execs2,
            n,
        ),
    decreases
            if n > 0 {
                n
            } else {
                0
            },
{
    if n > 0 {
        lemma_exec_graph_mem_prefix(ref_spec, graph, inp, execs1, execs2, n - 1);
        assert(execs1[n - 1] == execs2[n - 1]);
    }
}

spec fn choose_call_exec(call_spec: &OpSpec, cinp: &InputState) -> Execution {
    choose|exec: Execution| run_obligations(call_spec, cinp, &exec)
}

spec fn build_graph_execs(ref_spec: &OpSpec, graph: &GraphSpec, inp: &InputState, n: int) -> Seq<
    Execution,
>
    decreases
            if n > 0 {
                n
            } else {
                0
            },
{
    if n <= 0 {
        Seq::empty()
    } else {
        let prev = build_graph_execs(ref_spec, graph, inp, n - 1);
        let mem = exec_graph_mem(ref_spec, graph, inp, prev, n - 1);
        let cinp = call_input_state(ref_spec, graph, inp, &mem, n - 1);
        prev.push(choose_call_exec(&graph.calls@[n - 1].spec, &cinp))
    }
}

proof fn lemma_build_graph_execs_index(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    inp: &InputState,
    n: int,
    k: int,
)
    requires
        0 <= k < n <= graph.calls@.len(),
    ensures
        build_graph_execs(ref_spec, graph, inp, n).len() == n,
        ({
            let execs = build_graph_execs(ref_spec, graph, inp, n);
            let mem_k = exec_graph_mem(ref_spec, graph, inp, execs, k);
            let cinp_k = call_input_state(ref_spec, graph, inp, &mem_k, k);
            execs[k] == choose_call_exec(&graph.calls@[k].spec, &cinp_k)
        }),
    decreases n,
{
    let prev = build_graph_execs(ref_spec, graph, inp, n - 1);
    let execs = build_graph_execs(ref_spec, graph, inp, n);
    if n - 1 > 0 {
        lemma_build_graph_execs_index(ref_spec, graph, inp, n - 1, 0);
    }
    assert(prev.len() == n - 1);
    assert(execs.len() == n);
    if k == n - 1 {
        assert forall|j: int| 0 <= j < k implies prev[j] == execs[j] by {};
        lemma_exec_graph_mem_prefix(ref_spec, graph, inp, prev, execs, k);
    } else {
        lemma_build_graph_execs_index(ref_spec, graph, inp, n - 1, k);
        assert forall|j: int| 0 <= j < k implies prev[j] == execs[j] by {};
        lemma_exec_graph_mem_prefix(ref_spec, graph, inp, prev, execs, k);
        assert(execs[k] == prev[k]);
    }
}

/// Non-vacuity theorem for `CheckedGraph`: whenever every bound call kernel was
/// certified by `verikernel_check::verify`, the composed graph decomposition admits
/// a concrete satisfying execution sequence for every legal reference input.
pub proof fn lemma_checked_graph_non_vacuous<'a>(
    cg: &CheckedGraph<'a>,
    ref_s: Seq<u8>,
    graph: &GraphSpec,
)
    requires
        cg.bound_to(ref_s, graph),
        forall|i: int|
            #![trigger cg.kernel_at_spec(i)]
            0 <= i < graph.calls@.len() ==> exists|s: Seq<u8>, p: Seq<u8>, l: Seq<u8>| #[trigger]
                cg.kernel_at_spec(i).bound_to(s, p, l),
    ensures
        graph_ref_realizable(ref_s, graph),
{
    cg.lemma_unpack_bound_to(ref_s, graph);
    reveal(graph_ref_satisfied);
    reveal(graph_ref_realizable);
    let ref_spec = choose|ref_spec: OpSpec|
        #![trigger canonical_spec(ref_spec, ref_s)]
        canonical_spec(ref_spec, ref_s) && graph_satisfied(&ref_spec, graph);
    assert forall|inp: InputState| #[trigger] input_valid(&ref_spec, &inp) implies exists|
        execs: Seq<Execution>,
    |
        #![trigger exec_graph_mem(&ref_spec, graph, &inp, execs, graph.calls@.len() as int)]
        {
            &&& execs.len() == graph.calls@.len()
            &&& forall|k: int|
                #![trigger graph.calls@[k], execs[k]]
                0 <= k < graph.calls@.len() ==> {
                    let mem_k = exec_graph_mem(&ref_spec, graph, &inp, execs, k);
                    let cinp = call_input_state(&ref_spec, graph, &inp, &mem_k, k);
                    &&& call_inputs_ready(graph, &mem_k, k)
                    &&& input_valid(&graph.calls@[k].spec, &cinp)
                    &&& run_obligations(&graph.calls@[k].spec, &cinp, &execs[k])
                }
            &&& graph_final_obligations(
                &ref_spec,
                graph,
                &inp,
                &exec_graph_mem(&ref_spec, graph, &inp, execs, graph.calls@.len() as int),
            )
        } by {
        let n = graph.calls@.len() as int;
        let execs = build_graph_execs(&ref_spec, graph, &inp, n);
        if n > 0 {
            lemma_build_graph_execs_index(&ref_spec, graph, &inp, n, 0);
        }
        assert(execs.len() == n);
        assert forall|k: int| #![trigger graph.calls@[k], execs[k]] 0 <= k < n implies {
            let mem_k = exec_graph_mem(&ref_spec, graph, &inp, execs, k);
            let cinp = call_input_state(&ref_spec, graph, &inp, &mem_k, k);
            call_inputs_ready(graph, &mem_k, k) && input_valid(&graph.calls@[k].spec, &cinp)
                ==> run_obligations(&graph.calls@[k].spec, &cinp, &execs[k])
        } by {
            let mem_k = exec_graph_mem(&ref_spec, graph, &inp, execs, k);
            let cinp = call_input_state(&ref_spec, graph, &inp, &mem_k, k);
            if call_inputs_ready(graph, &mem_k, k) && input_valid(&graph.calls@[k].spec, &cinp) {
                lemma_build_graph_execs_index(&ref_spec, graph, &inp, n, k);
                let (s, p, l) = choose|s: Seq<u8>, p: Seq<u8>, l: Seq<u8>| #[trigger]
                    cg.kernel_at_spec(k).bound_to(s, p, l);
                let ptx = choose|ptx: Seq<u8>| #[trigger]
                    call_kernel_certified(graph.calls@[k].spec, s, p, l, ptx);
                reveal(call_kernel_certified);
                let (spec, prog, launch) = choose|
                    spec: OpSpec,
                    prog: KernelProgram,
                    launch: CoreLaunch,
                |
                    #![trigger canonical_spec(spec, s), canonical_program(prog, p), canonical_launch(launch, l)]
                    {
                        &&& canonical_spec(graph.calls@[k].spec, s)
                        &&& canonical_spec(spec, s)
                        &&& same_spec(spec, graph.calls@[k].spec)
                        &&& canonical_program(prog, p)
                        &&& canonical_launch(launch, l)
                        &&& kernel_satisfies_spec(&spec, &prog, &launch)
                        &&& spec_ptx_refines_program(launch, prog, ptx)
                    };
                lemma_same_spec_input_valid(&spec, &graph.calls@[k].spec, &cinp);
                let exec_w = lemma_kernel_has_execution(&spec, &prog, &launch, &cinp);
                lemma_same_spec_run_obligations(&spec, &graph.calls@[k].spec, &cinp, &exec_w);
                assert(run_obligations(&graph.calls@[k].spec, &cinp, &exec_w));
                assert(execs[k] == choose_call_exec(&graph.calls@[k].spec, &cinp));
                assert(run_obligations(&graph.calls@[k].spec, &cinp, &execs[k]));
            }
        };
        assert(graph_final_obligations(
            &ref_spec,
            graph,
            &inp,
            &exec_graph_mem(&ref_spec, graph, &inp, execs, n),
        ));
        assert forall|k: int| #![trigger graph.calls@[k], execs[k]] 0 <= k < n implies {
            let mem_k = exec_graph_mem(&ref_spec, graph, &inp, execs, k);
            let cinp = call_input_state(&ref_spec, graph, &inp, &mem_k, k);
            &&& call_inputs_ready(graph, &mem_k, k)
            &&& input_valid(&graph.calls@[k].spec, &cinp)
            &&& run_obligations(&graph.calls@[k].spec, &cinp, &execs[k])
        } by {
            let mem_k = exec_graph_mem(&ref_spec, graph, &inp, execs, k);
            let cinp = call_input_state(&ref_spec, graph, &inp, &mem_k, k);
            assert(call_inputs_ready(graph, &mem_k, k) && input_valid(
                &graph.calls@[k].spec,
                &cinp,
            ));
        };
    };
}

} // verus!
