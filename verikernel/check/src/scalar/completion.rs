//! Lift local stores and untouched inputs to the same completed grid image.
use super::coverage::*;
use super::float::*;
use super::image;
use crate::model_proofs::global_effects::core::*;
use crate::model_proofs::ideal::grid::*;
use crate::model_proofs::interference::*;
use crate::model_proofs::visibility::*;
use verikernel_model::effects::element::*;
use verikernel_model::effects::*;
use verikernel_model::global_effects::*;
use verikernel_model::ideal::grid::*;
use verikernel_model::ideal::*;
use verikernel_model::interference::*;
use verikernel_model::ir::FlatPtxLine;
use verikernel_model::launch::CoreParamDecl;
use verikernel_model::operational::*;
use verikernel_model::visibility::*;
use verimath_check::graph::{domain::*, formula::*};
use verimath_check::numerics::affine::Cell;
use verimath_model::analysis::Cut;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::{OpSpec, Storage};
use vstd::prelude::*;

pub mod joint;

verus! {

/// The observation is local to the thread that actually stored this cell.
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
    d: Storage,
    x: Float,
) -> bool {
    let ts = isolated_traces(lines, contexts, init, ns);
    let end = spec_trace_state_after(lines, contexts[t], init, ns[t]);
    let v = ideal_after(lines, contexts[t], init, ns[t])->Some_0;
    &&& occurrence(ts, t, j)
    &&& ts[t][j].is_write && ts[t][j].addr == a && ts[t][j].width == width(d)
    &&& spec_bytes_initialized(end.mem, a, width(d))
    &&& stored(x, original, d, load(d, end.mem, a), ideal_cell(end, v, d, a))
}

// An override may differ from the decoded value. Neither its equality nor
// equality of decoded values would suffice to transport the sign of zero.
proof fn lemma_merged_value(
    before: ThreadState,
    v: IdealValues,
    after: ThreadState,
    u: IdealValues,
    a: int,
    d: Storage,
)
    requires
        supported(d),
        spec_bytes_initialized(before.mem, a, width(d)),
        forall|b: int|
            a <= b < a + width(d) ==> #[trigger] byte_unchanged(before.mem, after.mem, b),
        u.words.get(a) == v.words.get(a),
    ensures
        spec_bytes_initialized(after.mem, a, width(d)),
        load(d, after.mem, a) == load(d, before.mem, a),
        ideal_cell(after, u, d, a) == ideal_cell(before, v, d, a),
{
    hide(ideal_scalar);
    reveal_with_fuel(spec_bytes_initialized, 5);
    assert(byte_unchanged(before.mem, after.mem, a));
    assert(byte_unchanged(before.mem, after.mem, a + 1));
    if d is F32 {
        assert(byte_unchanged(before.mem, after.mem, a + 2));
        assert(byte_unchanged(before.mem, after.mem, a + 3));
    }
}

// The sparse union cannot introduce an override for an untouched cell.
// Project the supplying fold back to its actual local event, at either width.
proof fn lemma_supplier(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    ns: Seq<nat>,
    a: int,
    x: Cut,
)
    requires
        isolated_returns(lines, contexts, init, ns),
        supplied_override(lines, contexts, init, ns, a, x),
    ensures
        exists|t: int| thread_writes_byte(isolated_traces(lines, contexts, init, ns), t, a),
{
    hide(ideal_after);
    hide(spec_step);
    hide(spec_trace_ends);
    let t = choose|t: int|
        0 <= t < contexts.len() && match #[trigger] ideal_after(lines, contexts[t], init, ns[t]) {
            Some(v) => v.words.contains_pair(a, x),
            None => false,
        };
    let ctx = contexts[t];
    let n = ns[t];
    let v = ideal_after(lines, ctx, init, n)->Some_0;
    let states = spec_isolated_views(lines, ctx, init, n);
    lemma_isolated_visibility(
        lines,
        ctx,
        init,
        n,
        StepOutcome::Terminated(spec_trace_state_after(lines, ctx, init, n)),
        n,
    );
    crate::model_proofs::ideal::views::lemma_visible_ideal_replay(lines, ctx, init, n, states, n);
    let last = crate::model_proofs::ideal::views::lemma_local_word_override(
        lines,
        ctx,
        states,
        n,
        a,
        v,
    );
    assert(last is Some);
    let ts = isolated_traces(lines, contexts, init, ns);
    assert(writes_byte(ts[t][last->Some_0], a));
    assert(thread_writes_byte(ts, t, a));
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
    words: Map<int, Cut>,
    w: Seq<Cell>,
    f: Seq<Float>,
)
    requires
        static_vectors(s),
        contexts.len() > 0,
        grid_ideal_completion(lines, contexts, init, ns, after, words),
        ownership::binding(s, inp, params, contexts[0], init.mem),
        tracking(s, inp, contexts[0], grid_events(isolated_traces(lines, contexts, init, ns)), w),
        w.len() == f.len(),
        forall|i: int|
            0 <= i < w.len() ==> {
                let c = #[trigger] w[i];
                let a = at(s, contexts[0], c.buffer, seq![c.index as int]);
                let d = buffer_dtype_at(s, c.buffer as int);
                &&& required(s, c)
                &&& exists|t: int, j: int| #[trigger]
                    writer_models(old_at(s, inp), lines, contexts, init, ns, t, j, a, d, f[i])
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
    hide(ownership::binding);
    hide(ownership::accesses_allowed);
    hide(ideal_after);
    hide(spec_trace_state_after);
    hide(stored);
    hide(ideal_cell);
    hide(load);
    hide(spec_bytes_initialized);
    let ctx = contexts[0];
    let ts = isolated_traces(lines, contexts, init, ns);
    let state = ThreadState { mem: after, ..init };
    let u = IdealValues { words, ..empty_ideal() };
    assert forall|i: int| 0 <= i < w.len() implies {
        let c = #[trigger] w[i];
        &&& required(s, c)
        &&& image::current(s, inp, ctx, state, u, c, f[i])
    } by {
        let c = w[i];
        let p = seq![c.index as int];
        let a = at(s, ctx, c.buffer, p);
        let d = buffer_dtype_at(s, c.buffer as int);
        let (t, j) = choose|t: int, j: int|
            writer_models(old_at(s, inp), lines, contexts, init, ns, t, j, a, d, f[i]);
        lemma_vector_index(s, inp, c.buffer as int, c.index as int);
        crate::model_proofs::effects_ownership::ownership::lemma_cell_bounds(
            s,
            inp,
            params,
            ctx,
            init.mem,
            c.buffer,
            p,
        );
        crate::model_proofs::global_effects::cell::lemma_declared(
            s,
            inp,
            params,
            ctx,
            init.mem,
            ts,
            c.buffer,
            p,
        );
        let end = spec_trace_state_after(lines, contexts[t], init, ns[t]);
        let v = ideal_after(lines, contexts[t], init, ns[t])->Some_0;
        assert forall|b: int| a <= b < a + width(d) implies #[trigger] byte_unchanged(
            end.mem,
            after,
            b,
        ) by {
            assert(writes_byte(ts[t][j], b));
            assert(thread_writes_byte(ts, t, b));
            lemma_isolated_byte(lines, contexts, init, ns, after, t, b);
        }
        assert(writes_byte(ts[t][j], a));
        lemma_grid_ideal_writer(lines, contexts, init, ns, after, words, t, a, width(d));
        lemma_merged_value(end, v, state, u, a, d);
    }
    assert forall|a: int| #[trigger] words.dom().contains(a) implies exists|t: int|
        thread_writes_byte(ts, t, a) by {
        assert(words.contains_pair(a, words[a]));
        lemma_supplier(lines, contexts, init, ns, a, words[a]);
    }
    lemma_originals(s, inp, params, ctx, init, ts, after, words, w);
}

// Tracking rules out any store at this cell's address, and ownership rules
// out partial overlaps. This includes readable cells not required to change.
proof fn lemma_originals(
    s: &OpSpec,
    inp: &InputState,
    params: Seq<CoreParamDecl>,
    ctx: ThreadContext,
    init: ThreadState,
    ts: Seq<Seq<MemoryEvent>>,
    after: Map<int, int>,
    words: Map<int, Cut>,
    w: Seq<Cell>,
)
    requires
        static_vectors(s),
        ownership::binding(s, inp, params, ctx, init.mem),
        tracking(s, inp, ctx, grid_events(ts), w),
        grid_completion(init.mem, after, ts),
        forall|a: int| #[trigger]
            words.dom().contains(a) ==> exists|t: int| thread_writes_byte(ts, t, a),
    ensures
        forall|c: Cell|
            declared(s, c) && readable_buffer(s, c.buffer as int) && !#[trigger] w.contains(c)
                ==> image::original(
                s,
                inp,
                ctx,
                ThreadState { mem: after, ..init },
                IdealValues { words, ..empty_ideal() },
                c,
            ),
{
    hide(ownership::binding);
    hide(ownership::accesses_allowed);
    hide(grid_completion);
    hide(ideal_cell);
    hide(load);
    hide(spec_bytes_initialized);
    let state = ThreadState { mem: after, ..init };
    let u = IdealValues { words, ..empty_ideal() };
    image::lemma_empty(s, inp, params, ctx, init.mem, init);
    assert forall|c: Cell|
        declared(s, c) && readable_buffer(s, c.buffer as int) && !#[trigger] w.contains(
            c,
        ) implies image::original(s, inp, ctx, state, u, c) by {
        let p = seq![c.index as int];
        let a = at(s, ctx, c.buffer, p);
        let d = buffer_dtype_at(s, c.buffer as int);
        lemma_vector_index(s, inp, c.buffer as int, c.index as int);
        crate::model_proofs::effects_ownership::ownership::lemma_cell_bounds(
            s,
            inp,
            params,
            ctx,
            init.mem,
            c.buffer,
            p,
        );
        crate::model_proofs::global_effects::cell::lemma_declared(
            s,
            inp,
            params,
            ctx,
            init.mem,
            ts,
            c.buffer,
            p,
        );
        if exists|t: int| thread_writes_byte(ts, t, a) {
            let t = choose|t: int| thread_writes_byte(ts, t, a);
            let j = choose|j: int| occurrence(ts, t, j) && writes_byte(#[trigger] ts[t][j], a);
            lemma_grid_index(ts, t, j);
            let e = grid_events(ts)[grid_index(ts, t, j)];
            assert(ownership::event_at(s, inp, ctx, e, c.buffer, p));
            assert(written(s, inp, ctx, grid_events(ts), c));
            assert(false);
        }
        crate::model_proofs::global_effects::cell::lemma_unwritten(
            init.mem,
            after,
            ts,
            a,
            width(d),
        );
        assert(!words.dom().contains(a));
        assert(!Seq::<Cell>::empty().contains(c));
        lemma_merged_value(init, empty_ideal(), state, u, a, d);
    }
}

} // verus!
