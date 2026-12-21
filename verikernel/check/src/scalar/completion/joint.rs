//! Transport the observed cells of the actual returned lanes, without a scalar replay.
use super::*;
use verikernel_model::satisfaction::grid::joint::*;
use verikernel_model::warp::rounds::WarpState;
use verimath_model::analysis::Cut;

verus! {

pub open spec fn writer_models(
    original: spec_fn(Cell) -> real,
    ends: Seq<WarpState>,
    t: int,
    j: int,
    a: int,
    d: Storage,
    x: Float,
) -> bool {
    let ts = traces(ends);
    let end = ends[t / 32].threads[t % 32];
    &&& occurrence(ts, t, j)
    &&& ts[t][j].is_write && ts[t][j].addr == a && ts[t][j].width == width(d)
    &&& spec_bytes_initialized(end.mem, a, width(d))
    &&& stored(x, original, d, load(d, end.mem, a), ideal_cell(end, lane_ideal(ends, t), d, a))
}

pub proof fn lemma_merged_image(
    s: &OpSpec,
    inp: &InputState,
    params: Seq<CoreParamDecl>,
    ctx: ThreadContext,
    init: ThreadState,
    ns: Seq<nat>,
    ends: Seq<WarpState>,
    after: Map<int, int>,
    words: Map<int, Cut>,
    w: Seq<Cell>,
    f: Seq<Float>,
)
    requires
        static_vectors(s),
        memory::framed(init, ns, ends),
        grid_completion(init.mem, after, traces(ends)),
        merged_words(ends, words),
        ownership::binding(s, inp, params, ctx, init.mem),
        tracking(s, inp, ctx, grid_events(traces(ends)), w),
        w.len() == f.len(),
        forall|i: int|
            0 <= i < w.len() ==> {
                let c = #[trigger] w[i];
                let a = at(s, ctx, c.buffer, seq![c.index as int]);
                let d = buffer_dtype_at(s, c.buffer as int);
                &&& required(s, c)
                &&& exists|t: int, j: int| #[trigger]
                    writer_models(old_at(s, inp), ends, t, j, a, d, f[i])
            },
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
    hide(ownership::binding);
    hide(ownership::accesses_allowed);
    hide(stored);
    hide(ideal_cell);
    hide(load);
    hide(spec_bytes_initialized);
    let ts = traces(ends);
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
        let (t, j) = choose|t: int, j: int| writer_models(old_at(s, inp), ends, t, j, a, d, f[i]);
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
        let end = ends[t / 32].threads[t % 32];
        assert(writes_byte(ts[t][j], a));
        assert(thread_writes_byte(ts, t, a));
        let k = crate::model_proofs::global_effects::cell::lemma_written(ts, t, a, width(d));
        assert forall|b: int| a <= b < a + width(d) implies #[trigger] byte_unchanged(
            end.mem,
            after,
            b,
        ) by {
            assert(latest_store(ts, t, k, b));
            assert(thread_writes_byte(ts, t, b));
            assert(grid_byte_effect(init.mem, after, ts, b));
            assert(after[b] == ts[t][k].bytes[b - a]);
            assert(trace_byte_effect(init.mem, after, ts[t], b));
            lemma_trace_byte_functional(init.mem, end.mem, after, ts[t], b);
        }
        crate::model_proofs::satisfaction_grid::joint_memory::lemma_framed_value(
            init,
            ns,
            ends,
            after,
            words,
            t,
            a,
        );
        lemma_merged_value(end, lane_ideal(ends, t), state, u, a, d);
    }
    assert forall|a: int| #[trigger] words.dom().contains(a) implies exists|t: int|
        thread_writes_byte(ts, t, a) by {
        assert(words.contains_pair(a, words[a]));
        let t = choose|t: int|
            0 <= t < ends.len() * 32 && (#[trigger] lane_ideal(ends, t)).words.contains_pair(
                a,
                words[a],
            );
        assert(lane_ideal(ends, t).words.dom().contains(a));
        assert(thread_writes_byte(ts, t, a));
    }
    lemma_originals(s, inp, params, ctx, init, ts, after, words, w);
}

} // verus!
