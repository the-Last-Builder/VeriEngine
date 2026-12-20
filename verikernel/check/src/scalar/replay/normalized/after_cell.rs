//! Per-cell post-execution memory agreement proof for normalized replay.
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

proof fn lemma_bf16_bytes_eq(w1: int, w2: int)
    requires
        0 <= w1 < 65536,
        0 <= w2 < 65536,
        element::bytes(Storage::Bf16, w1) == seq![w2 % 256, w2 / 256],
    ensures
        w1 == w2,
{
    let b1 = element::bytes(Storage::Bf16, w1);
    assert(b1[0] == w1 % 256);
    assert(b1[1] == (w1 / 256) % 256);
    assert(0 <= w1 / 256 < 256) by {
        lemma_fundamental_div_mod(w1, 256);
        lemma_mod_bound(w1, 256);
    }
    lemma_small_mod((w1 / 256) as nat, 256);
    lemma_fundamental_div_mod(w1, 256);
    lemma_fundamental_div_mod(w2, 256);
}

pub(super) proof fn lemma_after_cell(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    ms: &MatchedSpec,
    inp: &InputState,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
    ns: Seq<nat>,
    after: Map<int, int>,
    words: Map<int, Cut>,
    pos: Shape,
)
    requires
        spec_valid(s),
        ms.valid(s, l),
        contexts.len() == grid_threads(l),
        contexts.len() > 0,
        ns.len() == contexts.len(),
        cells::binding(s, inp, l.params@, contexts[0], mem),
        inside(buffer_shape(s, inp, ms.o_buf as int), pos),
        ({
            let lines = kernel_lines(p);
            let init = spec_initial_state_for_program(p, mem);
            let traces = isolated_traces(lines, contexts, init, ns);
            &&& grid_ideal_completion(lines, contexts, init, ns, after, words)
            &&& cells::accesses_allowed(s, inp, contexts[0], grid_events(traces))
            &&& cells::store_coverage(s, inp, contexts[0], grid_events(traces))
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
            let obs = cells::image::observation(s, inp, contexts[0], after, traces, Storage::F32);
            let state = ThreadState { mem: after, ..init };
            let v_grid = IdealValues { words, ..empty_ideal() };
            let reference = eval_expr(s, inp, pos, Seq::empty(), &ms.root);
            &&& pos.len() == 1
            &&& reference_value_defined(Storage::Bf16, reference)
            &&& verimath_model::opspec::value::quantity::agrees(
                reference,
                ideal_cell(
                    state,
                    v_grid,
                    Storage::Bf16,
                    element::at(s, contexts[0], ms.o_buf, pos),
                ),
            )
            &&& output_value_ok(s, inp, &obs, ms.o_buf as int, pos, &ms.root)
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
    let obs = cells::image::observation(s, inp, contexts[0], after, traces, Storage::F32);
    let state = ThreadState { mem: after, ..init };
    let v_grid = IdealValues { words, ..empty_ideal() };

    lemma_vector_shape(s, inp, ms.o_buf as int);
    assert(pos.len() == 1);
    let idx = pos[0];
    assert(pos =~= seq![idx]);
    assert(0 <= idx < ms.geom.heads as int * ms.geom.time as int * 128);
    lemma_output_surjective(ms.geom, l, idx);
    let t = ms.geom.thread_of_output(idx);
    let ti = t as int;
    let r = ms.geom.row_at(l, t);
    let o_addr = element::at(s, contexts[0], ms.o_buf, seq![r.output]);
    assert(f32_cell(s, inp, ms.o_buf, seq![r.output]));
    assert(!protected_location(s, ms.o_buf as int, seq![r.output]));
    crate::model_proofs::effects_ownership::ownership::lemma_cell_bounds(
        s,
        inp,
        l.params@,
        contexts[0],
        mem,
        ms.o_buf,
        seq![r.output],
    );
    let (tw, iw) = crate::model_proofs::effects_ownership::image::lemma_writer(
        s,
        inp,
        l.params@,
        contexts[0],
        mem,
        after,
        traces,
        ms.o_buf,
        seq![r.output],
    );
    assert(traces[ti].len() > 0);
    crate::model_proofs::effects_ownership::image::lemma_store_unique(
        s,
        inp,
        contexts[0],
        traces,
        tw,
        iw,
        ti,
        traces[ti].len() - 1,
    );
    assert(tw == ti && iw == traces[ti].len() - 1);

    let end = spec_trace_state_after(lines, contexts[ti], init, ns[ti]);
    let b_word = element::load(Storage::Bf16, end.mem, o_addr);
    let obs_word = element::load(Storage::Bf16, after, o_addr);
    lemma_bf16_bytes_eq(obs_word, b_word);
    assert(obs_word == b_word);
    assert((obs.bits)(ms.o_buf, seq![r.output]) == b_word);

    let e = score::environment(s, inp, r);
    let xs = ms.inputs().samples(e, r);
    let exact0 = xs.fold(0, ms.geom.time as int, Cut::point(0real));
    let y = exact0.numerator.div(exact0.mass);
    assert(supplied_override(lines, contexts, init, ns, o_addr, y)) by {
        let ut = ideal_after(lines, contexts[ti], init, ns[ti])->Some_0;
        assert(ut.words.contains_pair(o_addr, y));
    }
    assert(words.contains_pair(o_addr, y));
    assert(v_grid.words.get(o_addr) == Some(y));
    assert(ideal_cell(state, v_grid, Storage::Bf16, o_addr) == Some(y));

    assert(input_valid(s, inp)) by {
        reveal(cells::binding);
    }
    lemma_row_satisfied(s, l, ms, inp, &obs, t, b_word);
}

} // verus!
