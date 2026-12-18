//! Lift local store values and untouched input words to the common grid image.
use super::coverage::*;
use super::float::*;
use super::image;
use verikernel_model::effects::*;
use verikernel_model::global_effects::*;
use verikernel_model::ideal::grid::*;
use verikernel_model::ideal::*;
use verikernel_model::interference::*;
use verikernel_model::ir::FlatPtxLine;
use verikernel_model::launch::CoreParamDecl;
use verikernel_model::operational::*;
use verimath_check::graph::{domain::*, formula::*};
use verimath_check::numerics::affine::Cell;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::OpSpec;
use vstd::prelude::*;

pub mod joint;

verus! {

/// The observation is local to the thread that actually stored this word.
/// Grid completion separately guarantees that the ideal fold is defined.
pub open spec fn writer_models(
    original: spec_fn(Cell) -> real,
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    ns: Seq<nat>,
    t: int,
    j: int,
    a: int,
    x: Float,
) -> bool {
    let end = spec_trace_state_after(lines, contexts[t], init, ns[t]);
    let v = ideal_after(lines, contexts[t], init, ns[t])->Some_0;
    &&& 0 <= t < contexts.len()
    &&& f32_store_at(isolated_traces(lines, contexts, init, ns)[t], j, a)
    &&& spec_bytes_initialized(end.mem, a, 4)
    &&& models(x, original, spec_load_u32_le(end.mem, a), ideal_word(end, v, a))
}

// Transport the bits, not just the decoded value: the two zeros are distinct.
proof fn lemma_word_frame(before: Map<int, int>, after: Map<int, int>, a: int)
    requires
        spec_bytes_initialized(before, a, 4),
        forall|b: int| a <= b < a + 4 ==> #[trigger] byte_unchanged(before, after, b),
    ensures
        spec_bytes_initialized(after, a, 4),
        spec_load_u32_le(after, a) == spec_load_u32_le(before, a),
{
    reveal_with_fuel(spec_bytes_initialized, 5);
    assert(byte_unchanged(before, after, a));
    assert(byte_unchanged(before, after, a + 1));
    assert(byte_unchanged(before, after, a + 2));
    assert(byte_unchanged(before, after, a + 3));
}

proof fn lemma_writer_word(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    ns: Seq<nat>,
    after: Map<int, int>,
    words: Map<int, real>,
    t: int,
    j: int,
    a: int,
)
    requires
        grid_ideal_completion(lines, contexts, init, ns, after, words),
        cell::whole(isolated_traces(lines, contexts, init, ns), a, 4),
        0 <= t < contexts.len(),
        f32_store_at(isolated_traces(lines, contexts, init, ns)[t], j, a),
        spec_bytes_initialized(spec_trace_state_after(lines, contexts[t], init, ns[t]).mem, a, 4),
    ensures
        ({
            let end = spec_trace_state_after(lines, contexts[t], init, ns[t]);
            let v = ideal_after(lines, contexts[t], init, ns[t])->Some_0;
            &&& spec_bytes_initialized(after, a, 4)
            &&& spec_load_u32_le(after, a) == spec_load_u32_le(end.mem, a)
            &&& ideal_word(
                ThreadState { mem: after, ..init },
                IdealValues { words, ..empty_ideal() },
                a,
            ) == ideal_word(end, v, a)
        }),
{
    hide(ideal_after);
    hide(spec_trace_state_after);
    hide(spec_load_u32_le);
    hide(spec_bytes_initialized);
    hide(ideal_f32);
    let traces = isolated_traces(lines, contexts, init, ns);
    let end = spec_trace_state_after(lines, contexts[t], init, ns[t]);
    assert forall|b: int| a <= b < a + 4 implies #[trigger] byte_unchanged(end.mem, after, b) by {
        assert(writes_byte(traces[t][j], b));
        assert(thread_writes_byte(traces, t, b));
        lemma_isolated_byte(lines, contexts, init, ns, after, t, b);
    }
    lemma_word_frame(end.mem, after, a);
    // Equality of the optional entries also covers decoding with no override.
    assert(writes_byte(traces[t][j], a));
    lemma_grid_ideal_writer(lines, contexts, init, ns, after, words, t, a, 4);
}

spec fn unwritten(traces: Seq<Seq<MemoryEvent>>, a: int) -> bool {
    a % 4 == 0 && !(exists|t: int| thread_writes_byte(traces, t, a))
}

spec fn preserved(init: ThreadState, after: Map<int, int>, words: Map<int, real>, a: int) -> bool {
    &&& forall|b: int| a <= b < a + 4 ==> #[trigger] byte_unchanged(init.mem, after, b)
    &&& ideal_word(ThreadState { mem: after, ..init }, IdealValues { words, ..empty_ideal() }, a)
        == ideal_word(init, empty_ideal(), a)
}

spec fn merged_value(
    original: spec_fn(Cell) -> real,
    init: ThreadState,
    after: Map<int, int>,
    words: Map<int, real>,
    a: int,
    x: Float,
) -> bool {
    &&& spec_bytes_initialized(after, a, 4)
    &&& models(
        x,
        original,
        spec_load_u32_le(after, a),
        ideal_word(ThreadState { mem: after, ..init }, IdealValues { words, ..empty_ideal() }, a),
    )
}

pub proof fn lemma_merged_image(
    s: &OpSpec,
    inp: &InputState,
    params: Seq<CoreParamDecl>,
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    ns: Seq<nat>,
    after: Map<int, int>,
    words: Map<int, real>,
    w: Seq<Cell>,
    f: Seq<Float>,
)
    requires
        static_f32(s),
        contexts.len() > 0,
        grid_ideal_completion(lines, contexts, init, ns, after, words),
        f32_binding(s, inp, params, contexts[0], init.mem),
        f32_accesses_allowed(
            s,
            inp,
            contexts[0],
            grid_events(isolated_traces(lines, contexts, init, ns)),
        ),
        tracking(s, inp, contexts[0], grid_events(isolated_traces(lines, contexts, init, ns)), w),
        w.len() == f.len(),
        forall|i: int|
            0 <= i < w.len() ==> {
                let c = #[trigger] w[i];
                let a = f32_address(contexts[0], c.buffer, seq![c.index as int]);
                &&& required(s, c)
                &&& exists|t: int, j: int| #[trigger]
                    writer_models(old_at(s, inp), lines, contexts, init, ns, t, j, a, f[i])
            },
    ensures
        image::represented(
            s,
            inp,
            contexts[0],
            ThreadState { mem: after, ..init },
            IdealValues { words, ..empty_ideal() },
            w,
            f,
        ),
{
    hide(grid_ideal_completion);
    hide(f32_binding);
    hide(ideal_after);
    hide(spec_trace_state_after);
    hide(models);
    hide(ideal_word);
    hide(spec_load_u32_le);
    hide(spec_bytes_initialized);
    let ctx = contexts[0];
    let traces = isolated_traces(lines, contexts, init, ns);
    cell::lemma_words(s, inp, params, ctx, init.mem, traces);
    assert forall|i: int| 0 <= i < w.len() implies {
        let c = #[trigger] w[i];
        let a = f32_address(ctx, c.buffer, seq![c.index as int]);
        &&& required(s, c)
        &&& a % 4 == 0 ==> merged_value(old_at(s, inp), init, after, words, a, f[i])
    } by {
        let c = w[i];
        let a = f32_address(ctx, c.buffer, seq![c.index as int]);
        if a % 4 == 0 {
            let (t, j) = choose|t: int, j: int|
                writer_models(old_at(s, inp), lines, contexts, init, ns, t, j, a, f[i]);
            lemma_writer_word(lines, contexts, init, ns, after, words, t, j, a);
        }
    }
    assert forall|a: int| #[trigger] unwritten(traces, a) implies preserved(
        init,
        after,
        words,
        a,
    ) by {
        lemma_grid_ideal_unwritten(lines, contexts, init, ns, after, words, a);
    }
    lemma_image(s, inp, params, ctx, init, traces, after, words, w, f);
}

// The binding supplies alignment, and the ledger and permissions exclude even
// partial stores to untouched inputs. Neither argument depends on the scheduler.
proof fn lemma_image(
    s: &OpSpec,
    inp: &InputState,
    params: Seq<CoreParamDecl>,
    ctx: ThreadContext,
    init: ThreadState,
    traces: Seq<Seq<MemoryEvent>>,
    after: Map<int, int>,
    words: Map<int, real>,
    w: Seq<Cell>,
    f: Seq<Float>,
)
    requires
        static_f32(s),
        f32_binding(s, inp, params, ctx, init.mem),
        f32_accesses_allowed(s, inp, ctx, grid_events(traces)),
        tracking(s, inp, ctx, grid_events(traces), w),
        w.len() == f.len(),
        forall|i: int|
            0 <= i < w.len() ==> {
                let c = #[trigger] w[i];
                let a = f32_address(ctx, c.buffer, seq![c.index as int]);
                &&& required(s, c)
                &&& a % 4 == 0 ==> merged_value(old_at(s, inp), init, after, words, a, f[i])
            },
        forall|a: int| #[trigger] unwritten(traces, a) ==> preserved(init, after, words, a),
    ensures
        image::represented(
            s,
            inp,
            ctx,
            ThreadState { mem: after, ..init },
            IdealValues { words, ..empty_ideal() },
            w,
            f,
        ),
{
    hide(f32_binding);
    hide(models);
    hide(ideal_word);
    hide(spec_load_u32_le);
    hide(spec_bytes_initialized);
    let state = ThreadState { mem: after, ..init };
    let v = IdealValues { words, ..empty_ideal() };
    assert forall|i: int| 0 <= i < w.len() implies {
        let c = #[trigger] w[i];
        let a = f32_address(ctx, c.buffer, seq![c.index as int]);
        &&& required(s, c)
        &&& spec_bytes_initialized(after, a, 4)
        &&& models(f[i], old_at(s, inp), spec_load_u32_le(after, a), ideal_word(state, v, a))
    } by {
        let c = w[i];
        let p = seq![c.index as int];
        lemma_vector_index(s, inp, c.buffer as int, c.index as int);
        lemma_f32_cell_bounds(s, inp, params, ctx, init.mem, c.buffer, p);
    }
    image::lemma_empty(s, inp, params, ctx, init.mem, init);
    let events = grid_events(traces);
    assert forall|c: Cell|
        declared(s, c) && readable_buffer(s, c.buffer as int) && !#[trigger] w.contains(c) implies {
        let p = seq![c.index as int];
        let a = f32_address(ctx, c.buffer, p);
        &&& spec_bytes_initialized(after, a, 4)
        &&& spec_load_u32_le(after, a) == old_bits(inp, c.buffer as int, p)
        &&& ideal_word(state, v, a) == Some(old_at(s, inp)(c))
    } by {
        let p = seq![c.index as int];
        let a = f32_address(ctx, c.buffer, p);
        lemma_vector_index(s, inp, c.buffer as int, c.index as int);
        lemma_f32_cell_bounds(s, inp, params, ctx, init.mem, c.buffer, p);
        // Even an overlapping store would have to appear at this exact address.
        lemma_grid_byte(traces, a);
        lemma_f32_byte_writes(s, inp, params, ctx, init.mem, events, c.buffer, p, a);
        lemma_f32_write_index(s, inp, ctx, events, c.buffer, p);
        if exists|k: int| 0 <= k < events.len() && writes_byte(#[trigger] events[k], a) {
            let k = choose|k: int| 0 <= k < events.len() && writes_byte(#[trigger] events[k], a);
            assert(f32_write_indices(s, inp, ctx, events, c.buffer, p).contains(k));
            assert(written(s, inp, ctx, events, c));
            assert(false);
        }
        assert(unwritten(traces, a));
        assert(!Seq::<Cell>::empty().contains(c));
        lemma_word_frame(init.mem, after, a);
    }
}

} // verus!
