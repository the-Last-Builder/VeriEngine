//! Compose the vector witness on one completed byte map. The flattened event sequence
//! counts occurrences; it does not select a schedule or a winning writer.
use super::math::*;
use super::vector::*;
use crate::model_proofs::effects::core::*;
use crate::model_proofs::geometry::core::*;
use crate::model_proofs::global_effects::core::*;
use crate::model_proofs::ideal::grid::*;
use crate::model_proofs::interference::*;
use crate::model_proofs::operational::core::*;
use crate::model_proofs::satisfaction_grid::grid::*;
use verikernel_model::effects::element::ownership as cells;
use verikernel_model::effects::*;
use verikernel_model::geometry::*;
use verikernel_model::global_effects::*;
use verikernel_model::ideal::grid::*;
use verikernel_model::ideal::*;
use verikernel_model::interference::*;
use verikernel_model::ir::KernelProgram;
use verikernel_model::launch::CoreLaunch;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::grid::*;
use verikernel_model::satisfaction::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::expr::eval_expr;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::{OpSpec, Storage};
use vstd::prelude::*;

verus! {

spec fn copy_pair(inp: &InputState, ctx: ThreadContext, mem: Map<int, int>, t: int) -> Seq<
    MemoryEvent,
> {
    let pos = seq![t];
    vector_events(mem, f32_address(ctx, 0, pos), f32_address(ctx, 1, pos), old_bits(inp, 0, pos))
}

/// Each local event index also identifies its buffer: load 0, store 1.
proof fn lemma_vector_occurrences(
    s: &OpSpec,
    count: u64,
    l: &CoreLaunch,
    inp: &InputState,
    ctx: ThreadContext,
    mem: Map<int, int>,
    traces: Seq<Seq<MemoryEvent>>,
)
    requires
        vector_copy_spec(s, count),
        f32_binding(s, inp, l.params@, ctx, mem),
        traces.len() == count,
        forall|t: int| 0 <= t < count ==> #[trigger] traces[t] == copy_pair(inp, ctx, mem, t),
    ensures
        conflict_free(traces),
        f32_accesses_allowed(s, inp, ctx, grid_events(traces)),
        f32_store_coverage(s, inp, ctx, grid_events(traces)),
{
    hide(input_valid);
    hide(buffer_shape);
    hide(old_bits);
    hide(spec_mem_bytes_le);
    hide(spec_u32_le_bytes);
    hide(well_formed);
    hide(formula_defined);
    hide(f32_binding);
    hide(f32_accesses_allowed);
    hide(f32_store_coverage);
    hide(conflict_free);
    assert(input_valid(s, inp)) by {
        reveal(f32_binding);
    }
    lemma_vector_copy_valid(s, count);
    // Keep the pairwise overlap query separate from the existential permission
    // and coverage witnesses. Only the overlap lemma needs the binding's ranges.
    assert(conflict_free(traces)) by {
        reveal(conflict_free);
        assert forall|t: int, i: int, u: int, j: int|
            occurrence(traces, t, i) && occurrence(traces, u, j) && t != u implies !conflicts(
            #[trigger] traces[t][i],
            #[trigger] traces[u][j],
        ) by {
            if conflicts(traces[t][i], traces[u][j]) {
                assert(i == 0 || i == 1);
                assert(j == 0 || j == 1);
                assert(f32_event_at(s, inp, ctx, traces[t][i], i as u32, seq![t]));
                assert(f32_event_at(s, inp, ctx, traces[u][j], j as u32, seq![u]));
                lemma_f32_overlap(
                    s,
                    inp,
                    l.params@,
                    ctx,
                    mem,
                    i as u32,
                    seq![t],
                    j as u32,
                    seq![u],
                );
                assert(seq![t][0] == seq![u][0]);
            }
        }
    }
    assert(f32_accesses_allowed(s, inp, ctx, grid_events(traces))) by {
        reveal(f32_accesses_allowed);
        assert forall|t: int| 0 <= t < count implies f32_accesses_allowed(
            s,
            inp,
            ctx,
            #[trigger] traces[t],
        ) by {
            assert forall|i: int| 0 <= i < traces[t].len() implies exists|b: u32, pos: Shape|
                f32_permitted_at(s, inp, ctx, #[trigger] traces[t][i], b, pos) by {
                assert(i == 0 || i == 1);
                assert(f32_permitted_at(s, inp, ctx, traces[t][i], i as u32, seq![t]));
            }
        }
        lemma_grid_accesses_allowed(s, inp, ctx, traces);
    }
    assert forall|b: u32, pos: Shape| #[trigger]
        f32_cell(s, inp, b, pos) && !protected_location(s, b as int, pos) implies exists|
        t: int,
        i: int,
    |
        0 <= t < traces.len() && #[trigger] f32_store_at(
            traces[t],
            i,
            f32_address(ctx, b, pos),
        ) by {
        assert(b == 1);
        assert(0 <= pos[0] < count);
        assert(f32_store_at(traces[pos[0]], 1, f32_address(ctx, b, pos)));
    }
    assert forall|t: int, i: int, u: int, j: int|
        occurrence(traces, t, i) && occurrence(traces, u, j) && #[trigger] traces[t][i].is_write
            && #[trigger] traces[u][j].is_write && traces[t][i].addr == traces[u][j].addr implies t
        == u && i == j by {
        assert(i == 0 || i == 1);
        assert(j == 0 || j == 1);
        assert(i == 1 && j == 1);
    }
    lemma_grid_store_coverage(s, inp, ctx, traces);
}

/// Compare the exact graph and its independent numeric policy to the same readback.
proof fn lemma_vector_observation(s: &OpSpec, count: u64, inp: &InputState, exec: &Execution)
    requires
        vector_copy_spec(s, count),
        input_valid(s, inp),
        buffer_shape(s, inp, 1) == seq![count as int],
        forall|pos: Shape|
            inside(seq![count as int], pos) ==> #[trigger] (exec.bits)(1, pos) == old_bits(
                inp,
                0,
                pos,
            ),
    ensures
        f32_transport_algebraic(s, inp, exec),
        outputs_numeric_satisfied(s, inp, exec),
{
    hide(input_valid);
    hide(outputs_numeric_satisfied);
    hide(eval_expr);
    lemma_vector_copy_outputs(s, count, inp, exec);
    assert forall|pos: Shape| #[trigger] inside(seq![count as int], pos) implies {
        let bits = (exec.bits)(1, pos);
        let ideal = eval_expr(s, inp, pos, seq![], &s.math.outputs@[0].body);
        &&& Storage::F32.finite(bits)
        &&& reference_value_defined(Storage::F32, ideal)
        &&& quantity::agrees(ideal, Some(Cut::point(Storage::F32.decode(bits))))
    } by {
        lemma_vector_copy_read(s, count, inp, pos);
    }
}

proof fn lemma_vector_image(
    s: &OpSpec,
    count: u64,
    l: &CoreLaunch,
    inp: &InputState,
    ctx: ThreadContext,
    mem: Map<int, int>,
    traces: Seq<Seq<MemoryEvent>>,
    after: Map<int, int>,
)
    requires
        vector_copy_spec(s, count),
        f32_binding(s, inp, l.params@, ctx, mem),
        traces.len() == count,
        forall|t: int| 0 <= t < count ==> #[trigger] traces[t] == copy_pair(inp, ctx, mem, t),
        f32_accesses_allowed(s, inp, ctx, grid_events(traces)),
        f32_store_coverage(s, inp, ctx, grid_events(traces)),
        grid_completion(mem, after, traces),
    ensures
        forall|b: u32, pos: Shape| #[trigger]
            f32_cell(s, inp, b, pos) ==> spec_bytes_initialized(after, f32_address(ctx, b, pos), 4),
        ({
            let exec = grid_f32_observation(s, inp, ctx, after, traces, Storage::F32);
            &&& f32_transport_algebraic(s, inp, &exec)
            &&& outputs_numeric_satisfied(s, inp, &exec)
        }),
{
    hide(input_valid);
    hide(buffer_shape);
    hide(well_formed);
    hide(formula_defined);
    hide(old_bits);
    hide(grid_completion);
    hide(f32_accesses_allowed);
    hide(f32_store_coverage);
    hide(spec_load_u32_le);
    hide(spec_u32_le_bytes);
    hide(spec_mem_bytes_le);
    hide(grid_f32_observation);
    hide(effects_satisfied);
    hide(f32_transport_algebraic);
    hide(outputs_numeric_satisfied);
    lemma_vector_copy_valid(s, count);
    lemma_grid_f32_effects(s, inp, l.params@, ctx, mem, after, traces, Storage::F32);
    let exec = grid_f32_observation(s, inp, ctx, after, traces, Storage::F32);
    assert forall|pos: Shape| inside(seq![count as int], pos) implies #[trigger] (exec.bits)(1, pos)
        == old_bits(inp, 0, pos) by {
        let t = pos[0];
        assert(0 <= t < count);
        assert(pos =~= seq![t]);
        assert(f32_cell(s, inp, 0, pos));
        let word = old_bits(inp, 0, pos);
        assert(spec_load_u32_le(mem, f32_address(ctx, 0, pos)) == word);
        assert(0 <= word < 4294967296) by {
            reveal(spec_load_u32_le);
        }
        assert(f32_store_at(traces[t], 1, f32_address(ctx, 1, pos)));
        lemma_grid_f32_store_readback(
            s,
            inp,
            l.params@,
            ctx,
            mem,
            after,
            traces,
            Storage::F32,
            1,
            pos,
            t,
            1,
            word,
        );
    }
    lemma_vector_observation(s, count, inp, &exec);
}

/// All threads use the original binding and their own projection of the joint stream.
pub(super) proof fn lemma_vector_copy_grid_return(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    count: u64,
    inp: &InputState,
    base: ThreadContext,
    mem: Map<int, int>,
    choices: spec_fn(nat, nat) -> int,
)
    requires
        vector_copy_spec(s, count),
        vector_copy_program(p, l.block[0]),
        vector_copy_launch(l),
        count == grid_threads(l),
        f32_binding(s, inp, l.params@, base, mem),
    ensures
        ({
            let contexts = grid_contexts(l, base, choices);
            exists|ns: Seq<nat>, after: Map<int, int>|
                grid_return(s, p, inp, contexts, mem, ns, after)
        }),
{
    hide(spec_trace_ends);
    hide(spec_trace_state_after);
    hide(spec_trace_outcome);
    hide(spec_collect_trace_events);
    hide(spec_load_u32_le);
    hide(spec_store_u32_le);
    hide(vector_events);
    hide(input_valid);
    hide(buffer_shape);
    hide(well_formed);
    hide(formula_defined);
    hide(transport_lines);
    hide(f32_accesses_allowed);
    hide(f32_store_coverage);
    hide(grid_completion);
    hide(grid_ideal_outputs_match);
    hide(f32_transport_algebraic);
    hide(outputs_numeric_satisfied);
    hide(grid_return);
    let contexts = grid_contexts(l, base, choices);
    let ns = Seq::new(grid_threads(l), |_: int| 11nat);
    let lines = kernel_lines(p);
    let init = spec_initial_state_for_program(p, mem);
    let traces = isolated_traces(lines, contexts, init, ns);
    lemma_grid_context_binding(s, l, inp, base, mem, 0, choices, base.scalar_choices);
    crate::model_proofs::effects_ownership::ownership::lemma_f32_binding(
        s,
        inp,
        l.params@,
        base,
        mem,
    );
    crate::model_proofs::effects_ownership::ownership::lemma_f32_binding(
        s,
        inp,
        l.params@,
        contexts[0],
        mem,
    );
    assert(cells::words::all(s));
    lemma_vector_copy_valid(s, count);
    assert(vector_copy_buffers(s, inp, l));
    assert forall|t: int| 0 <= t < count implies vector_copy_trace(
        s,
        p,
        inp,
        #[trigger] contexts[t],
        mem,
        t,
    ) by {
        lemma_vector_copy_trace(s, p, l, inp, base, mem, choices, t as nat);
    }
    assert(transport_lines(lines));
    assert forall|t: nat| t < contexts.len() implies {
        let ctx = contexts[t as int];
        let n = #[trigger] ns[t as int];
        spec_trace_ends(
            lines,
            ctx,
            init,
            n,
            StepOutcome::Terminated(spec_trace_state_after(lines, ctx, init, n)),
        )
    } by {
        assert(vector_copy_trace(s, p, inp, contexts[t as int], mem, t as int));
    }
    assert(isolated_returns(lines, contexts, init, ns));
    assert forall|t: int| 0 <= t < count implies #[trigger] traces[t] == copy_pair(
        inp,
        contexts[0],
        mem,
        t,
    ) by {
        assert(vector_copy_trace(s, p, inp, contexts[t], mem, t));
    }
    lemma_vector_occurrences(s, count, l, inp, contexts[0], mem, traces);
    crate::model_proofs::effects_ownership::words::lemma_permissions(
        s,
        inp,
        contexts[0],
        grid_events(traces),
    );
    assert forall|t: int| 0 <= t < contexts.len() implies cells::accesses_allowed(
        s,
        inp,
        #[trigger] contexts[t],
        spec_collect_trace_events(lines, contexts[t], init, ns[t]),
    ) by {
        assert(vector_copy_trace(s, p, inp, contexts[t], mem, t));
        crate::model_proofs::effects_ownership::words::lemma_permissions(
            s,
            inp,
            contexts[t],
            traces[t],
        );
    }
    assert forall|after: Map<int, int>| #[trigger] grid_completion(mem, after, traces) implies {
        &&& grid_ideal_outputs_match(s, inp, lines, contexts, init, ns, after)
        &&& outputs_numeric_satisfied(
            s,
            inp,
            &cells::image::observation(s, inp, contexts[0], after, traces, Storage::F32),
        )
    } by {
        lemma_vector_image(s, count, l, inp, contexts[0], mem, traces, after);
        crate::model_proofs::effects_ownership::words::lemma_observation(
            s,
            inp,
            contexts[0],
            after,
            traces,
            Storage::F32,
        );
        lemma_grid_transport_outputs_match(s, inp, l.params@, lines, contexts, init, ns, after);
    }
    lemma_grid_return_intro(s, p, l, inp, contexts, mem, ns);
}

/// A second purported return length must collect the very same events.
proof fn lemma_vector_return_length(
    p: &KernelProgram,
    ctx: ThreadContext,
    mem: Map<int, int>,
    n: nat,
)
    requires
        ({
            let lines = kernel_lines(p);
            let init = spec_initial_state_for_program(p, mem);
            &&& spec_trace_events(
                lines,
                ctx,
                init,
                11,
                spec_collect_trace_events(lines, ctx, init, 11),
            )
            &&& spec_trace_ends(
                lines,
                ctx,
                init,
                n,
                StepOutcome::Terminated(spec_trace_state_after(lines, ctx, init, n)),
            )
        }),
    ensures
        n == 11,
{
    hide(spec_trace_ends);
    hide(spec_trace_events);
    hide(spec_trace_state_after);
    hide(spec_collect_trace_events);
    let lines = kernel_lines(p);
    let init = spec_initial_state_for_program(p, mem);
    lemma_trace_ends_events_adequate_unique(
        lines,
        ctx,
        init,
        n,
        StepOutcome::Terminated(spec_trace_state_after(lines, ctx, init, n)),
    );
    lemma_trace_events_unique(
        lines,
        ctx,
        init,
        n,
        11,
        spec_collect_trace_events(lines, ctx, init, n),
        spec_collect_trace_events(lines, ctx, init, 11),
    );
}

/// No choice of lengths or completed bytes removes the two stores of word 32.
pub(super) proof fn lemma_vector_copy_stride_no_return(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    base: ThreadContext,
    mem: Map<int, int>,
    choices: spec_fn(nat, nat) -> int,
)
    requires
        vector_copy_spec(s, 66),
        f32_binding(s, inp, l.params@, base, mem),
        vector_copy_program(p, 32),
        vector_copy_launch(l),
        grid_ctas(l) == 2,
        l.block[0] == 33,
    ensures
        ({
            let contexts = grid_contexts(l, base, choices);
            !(exists|ns: Seq<nat>, after: Map<int, int>|
                grid_return(s, p, inp, contexts, mem, ns, after))
        }),
{
    hide(f32_binding);
    hide(vector_copy_spec);
    hide(spec_trace_ends);
    hide(spec_trace_events);
    hide(spec_trace_state_after);
    hide(spec_trace_outcome);
    hide(spec_collect_trace_events);
    hide(spec_load_u32_le);
    hide(spec_store_u32_le);
    hide(vector_events);
    hide(grid_completion);
    hide(grid_ideal_outputs_match);
    hide(run_obligations);
    hide(f32_accesses_allowed);
    hide(f32_store_coverage);
    let contexts = grid_contexts(l, base, choices);
    if exists|ns: Seq<nat>, after: Map<int, int>| grid_return(s, p, inp, contexts, mem, ns, after) {
        let (ns, after) = choose|ns: Seq<nat>, after: Map<int, int>|
            grid_return(s, p, inp, contexts, mem, ns, after);
        let lines = kernel_lines(p);
        let init = spec_initial_state_for_program(p, mem);
        let traces = isolated_traces(lines, contexts, init, ns);
        lemma_vector_copy_stride_alias(s, p, l, inp, base, mem, choices);
        lemma_vector_return_length(p, contexts[32], mem, ns[32]);
        lemma_vector_return_length(p, contexts[33], mem, ns[33]);
        assert(occurrence(traces, 32, 1) && occurrence(traces, 33, 1));
        assert(conflicts(traces[32][1], traces[33][1]));
        assert(false);
    }
}

/// Every local run still returns, but no store occurrence supplies the last cell.
pub(super) proof fn lemma_vector_copy_stride_omits_last(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    base: ThreadContext,
    mem: Map<int, int>,
    choices: spec_fn(nat, nat) -> int,
)
    requires
        vector_copy_spec(s, 66),
        f32_binding(s, inp, l.params@, base, mem),
        vector_copy_program(p, 32),
        vector_copy_launch(l),
        grid_ctas(l) == 2,
        l.block[0] == 33,
    ensures
        ({
            let contexts = grid_contexts(l, base, choices);
            let ns = Seq::new(grid_threads(l), |_: int| 11nat);
            let lines = kernel_lines(p);
            let init = spec_initial_state_for_program(p, mem);
            let events = grid_events(isolated_traces(lines, contexts, init, ns));
            &&& isolated_returns(lines, contexts, init, ns)
            &&& forall|k: int|
                !#[trigger] f32_store_at(events, k, f32_address(base, 1, seq![65int]))
        }),
{
    hide(input_valid);
    hide(buffer_shape);
    hide(formula_defined);
    hide(well_formed);
    hide(spec_trace_ends);
    hide(spec_trace_state_after);
    hide(spec_trace_outcome);
    hide(spec_collect_trace_events);
    hide(spec_load_u32_le);
    hide(spec_store_u32_le);
    hide(spec_mem_bytes_le);
    hide(spec_u32_le_bytes);
    hide(f32_accesses_allowed);
    let contexts = grid_contexts(l, base, choices);
    let ns = Seq::new(grid_threads(l), |_: int| 11nat);
    let lines = kernel_lines(p);
    let init = spec_initial_state_for_program(p, mem);
    let traces = isolated_traces(lines, contexts, init, ns);
    let events = grid_events(traces);
    let last = f32_address(base, 1, seq![65int]);
    lemma_vector_copy_valid(s, 66);
    assert(grid_threads(l) == 66);
    assert(vector_copy_buffers(s, inp, l));
    assert forall|t: nat| t < contexts.len() implies {
        let ctx = contexts[t as int];
        let n = #[trigger] ns[t as int];
        &&& spec_trace_ends(
            lines,
            ctx,
            init,
            n,
            StepOutcome::Terminated(spec_trace_state_after(lines, ctx, init, n)),
        )
        &&& forall|i: int| !#[trigger] f32_store_at(traces[t as int], i, last)
    } by {
        lemma_thread_coords(l, t);
        let index = vector_index(l, t, 32);
        assert(0 <= index <= 64);
        lemma_vector_copy_trace_at(s, p, l, inp, base, mem, choices, t, 32);
        assert forall|i: int| !#[trigger] f32_store_at(traces[t as int], i, last) by {
            if f32_store_at(traces[t as int], i, last) {
                assert(i == 0 || i == 1);
            }
        }
    }
    assert forall|k: int| !#[trigger] f32_store_at(events, k, last) by {
        if f32_store_at(events, k, last) {
            lemma_grid_origin(traces, k);
            let (t, i) = grid_origin(traces, k);
            assert(ns[(t as nat) as int] == 11);
            assert(f32_store_at(traces[t], i, last));
        }
    }
}

} // verus!
