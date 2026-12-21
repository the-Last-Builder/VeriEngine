//! Output store coverage proof for normalized replay.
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

pub(super) proof fn lemma_store_coverage(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    ms: &MatchedSpec,
    inp: &InputState,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
    ns: Seq<nat>,
)
    requires
        spec_valid(s),
        ms.valid(s, l),
        contexts.len() == grid_threads(l),
        ns.len() == contexts.len(),
        cells::binding(s, inp, l.params@, contexts[0], mem),
        ({
            let lines = kernel_lines(p);
            let init = spec_initial_state_for_program(p, mem);
            let traces = isolated_traces(lines, contexts, init, ns);
            forall|t: int|
                0 <= t < contexts.len() ==> {
                    let evs = #[trigger] traces[t];
                    let r = ms.geom.row_at(l, t as nat);
                    &&& evs.len() > 0
                    &&& (forall|ei: int| 0 <= ei < evs.len() - 1 ==> !(#[trigger] evs[ei]).is_write)
                    &&& evs.last().is_write
                    &&& evs.last().addr == element::at(s, contexts[0], ms.o_buf, seq![r.output])
                    &&& evs.last().width == 2
                }
        }),
    ensures
        cells::store_coverage(
            s,
            inp,
            contexts[0],
            grid_events(
                isolated_traces(
                    kernel_lines(p),
                    contexts,
                    spec_initial_state_for_program(p, mem),
                    ns,
                ),
            ),
        ),
{
    hide(spec_valid);
    hide(cells::binding);
    hide(spec_step);
    hide(spec_collect_trace_events);
    let lines = kernel_lines(p);
    let init = spec_initial_state_for_program(p, mem);
    let traces = isolated_traces(lines, contexts, init, ns);
    let events = grid_events(traces);
    lemma_vector_shape(s, inp, ms.o_buf as int);

    assert forall|b: u32, pos: Shape| #[trigger]
        f32_cell(s, inp, b, pos) && !protected_location(s, b as int, pos) implies exists|i: int|
        0 <= i < events.len() && #[trigger] events[i].is_write && cells::event_at(
            s,
            inp,
            contexts[0],
            events[i],
            b,
            pos,
        ) by {
        assert(b == ms.o_buf);
        assert(pos.len() == 1);
        let idx = pos[0];
        assert(pos =~= seq![idx]);
        assert(0 <= idx < ms.geom.heads as int * ms.geom.time as int * 128);
        lemma_output_surjective(ms.geom, l, idx);
        let t = ms.geom.thread_of_output(idx) as int;
        let last_i = traces[t].len() - 1;
        crate::model_proofs::interference::lemma_grid_index(traces, t, last_i);
        let k = grid_index(traces, t, last_i);
        assert(events[k] == traces[t][last_i]);
        assert(events[k].is_write && cells::event_at(s, inp, contexts[0], events[k], b, pos));
    }

    assert forall|i: int, j: int|
        0 <= i < j < events.len() && #[trigger] events[i].is_write
            && #[trigger] events[j].is_write implies events[i].addr != events[j].addr by {
        lemma_grid_origin(traces, i);
        lemma_grid_origin(traces, j);
        let (t1, i1) = grid_origin(traces, i);
        let (t2, i2) = grid_origin(traces, j);
        assert(i1 == traces[t1].len() - 1);
        assert(i2 == traces[t2].len() - 1);
        assert(t1 != t2);
        if events[i].addr == events[j].addr {
            assert(ms.geom.row_at(l, t1 as nat).output == ms.geom.row_at(l, t2 as nat).output);
            lemma_output_injective(ms.geom, l, t1 as nat, t2 as nat);
        }
    }
}

} // verus!
