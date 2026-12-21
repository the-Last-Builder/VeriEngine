//! Whole-grid post-execution memory agreement proof for normalized replay.
use super::after_cell::*;
use super::geometry::*;
use super::program::*;
use super::spec::*;
use crate::model_proofs::geometry::core::*;
use crate::model_proofs::global_effects::core::*;
use crate::model_proofs::ideal::grid::*;
use crate::model_proofs::interference::*;
use crate::model_proofs::satisfaction_grid::grid::*;
use verikernel_model::effects::element::ownership as cells;
use verikernel_model::effects::*;
use verikernel_model::geometry::*;
use verikernel_model::global_effects::*;
use verikernel_model::ideal::grid::*;
use verikernel_model::ideal::*;
use verikernel_model::interference::{self, *};
use verikernel_model::ir::*;
use verikernel_model::launch::CoreLaunch;
use verikernel_model::machine::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::grid::*;
use verikernel_model::satisfaction::*;
use verimath_check::graph::domain::*;
use verimath_check::graph::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::expr::weighted::application::grouped::score;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::{Access, Expr, OpSpec, Sort, Storage, ValueId};
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

pub(super) proof fn lemma_after_matches(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    ms: &MatchedSpec,
    mp: &MatchedProgram,
    inp: &InputState,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
    ns: Seq<nat>,
    after: Map<int, int>,
)
    requires
        spec_valid(s),
        ms.valid(s, l),
        contexts.len() == grid_threads(l),
        contexts.len() > 0,
        ns.len() == contexts.len(),
        cells::binding(s, inp, l.params@, contexts[0], mem),
        ({
            let lines = kernel_lines(p);
            let init = spec_initial_state_for_program(p, mem);
            let traces = isolated_traces(lines, contexts, init, ns);
            &&& isolated_returns(lines, contexts, init, ns)
            &&& conflict_free(traces)
            &&& cells::accesses_allowed(s, inp, contexts[0], grid_events(traces))
            &&& cells::store_coverage(s, inp, contexts[0], grid_events(traces))
            &&& grid_completion(mem, after, traces)
            &&& forall|t: int|
                0 <= t < contexts.len() ==> {
                    let end = spec_trace_state_after(lines, contexts[t], init, ns[t]);
                    let u = ideal_after(lines, contexts[t], init, ns[t]);
                    let evs = #[trigger] traces[t];
                    let r = ms.geom.row_at(l, t as nat);
                    let e = score::environment(s, inp, r);
                    let xs = ms.inputs().samples(e, r);
                    let exact0 = xs.fold(0, ms.geom.time as int, Cut::point(0real));
                    let y = exact0.numerator.div(exact0.mass);
                    let o_addr = element::at(s, contexts[0], ms.o_buf, seq![r.output]);
                    let b_word = element::load(Storage::Bf16, end.mem, o_addr);
                    &&& evs.len() > 0
                    &&& (forall|ei: int| 0 <= ei < evs.len() - 1 ==> !(#[trigger] evs[ei]).is_write)
                    &&& evs.last().is_write
                    &&& evs.last().addr == o_addr
                    &&& evs.last().width == 2
                    &&& evs.last().bytes == seq![b_word % 256, b_word / 256]
                    &&& u == Some(
                        IdealValues {
                            words: Map::<int, Cut>::empty().insert(o_addr, y),
                            ..u->Some_0
                        },
                    )
                    &&& Storage::Bf16.finite(b_word)
                    &&& 0 <= b_word < 65536
                    &&& Cut::point(Storage::Bf16.decode(b_word)).sub(y).abs().le(
                        Cut::point(real_dy(ms.abs_tol)),
                    )
                }
        }),
    ensures
        ({
            let lines = kernel_lines(p);
            let init = spec_initial_state_for_program(p, mem);
            let traces = isolated_traces(lines, contexts, init, ns);
            &&& grid_ideal_outputs_match(s, inp, lines, contexts, init, ns, after)
            &&& outputs_numeric_satisfied(
                s,
                inp,
                &cells::image::observation(s, inp, contexts[0], after, traces, Storage::F32),
            )
        }),
{
    hide(spec_valid);
    hide(cells::binding);
    hide(spec_step);
    hide(ideal_after);
    hide(spec_trace_state_after);
    hide(spec_collect_trace_events);
    let lines = kernel_lines(p);
    let init = spec_initial_state_for_program(p, mem);
    let traces = isolated_traces(lines, contexts, init, ns);
    assert(defined_folds(lines, contexts, init, ns)) by {
        assert forall|t: int| 0 <= t < contexts.len() implies #[trigger] ideal_after(
            lines,
            contexts[t],
            init,
            ns[t],
        ) is Some by {
            assert(traces[t].len() > 0);
        }
    }
    lemma_grid_ideal_exists(lines, contexts, init, ns);
    let (actual, words) = choose|actual: Map<int, int>, words: Map<int, Cut>|
        grid_ideal_completion(lines, contexts, init, ns, actual, words);
    lemma_grid_completion_unique(mem, actual, after, traces);
    assert(actual == after);

    let obs = cells::image::observation(s, inp, contexts[0], after, traces, Storage::F32);
    let state = ThreadState { mem: after, ..init };
    let v_grid = IdealValues { words, ..empty_ideal() };

    assert forall|pos: Shape| #[trigger]
        inside(buffer_shape(s, inp, ms.o_buf as int), pos) implies {
        let reference = eval_expr(s, inp, pos, Seq::empty(), &ms.root);
        &&& pos.len() == 1
        &&& reference_value_defined(Storage::Bf16, reference)
        &&& verimath_model::opspec::value::quantity::agrees(
            reference,
            ideal_cell(state, v_grid, Storage::Bf16, element::at(s, contexts[0], ms.o_buf, pos)),
        )
        &&& output_value_ok(s, inp, &obs, ms.o_buf as int, pos, &ms.root)
    } by {
        lemma_after_cell(s, p, l, ms, inp, contexts, mem, ns, after, words, pos);
    }

    assert(ideal_image_matches(s, inp, contexts[0], state, v_grid)) by {
        reveal(cells::binding);
        assert(contexts[0].params_u64.dom().contains(ms.o_buf));
    }
    assert(grid_ideal_outputs_match(s, inp, lines, contexts, init, ns, after));
    assert(outputs_numeric_satisfied(s, inp, &obs));
}

} // verus!
