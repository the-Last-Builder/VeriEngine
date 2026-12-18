//! Transport the observed words of the actual returned lanes, without a scalar replay.
use super::*;
use verikernel_model::satisfaction::grid::joint::*;
use verikernel_model::warp::rounds::WarpState;

verus! {

pub open spec fn writer_models(
    inp: &InputState,
    ends: Seq<WarpState>,
    t: int,
    j: int,
    a: int,
    x: Float,
) -> bool {
    let end = ends[t / 32].threads[t % 32];
    &&& 0 <= t < 32 * ends.len()
    &&& f32_store_at(traces(ends)[t], j, a)
    &&& spec_bytes_initialized(end.mem, a, 4)
    &&& models(
        x,
        old_at(inp),
        spec_load_u32_le(end.mem, a),
        ideal_word(end, lane_ideal(ends, t), a),
    )
}

pub proof fn lemma_merged_image(
    s: &OpSpec,
    inp: &InputState,
    params: Seq<CoreParamDecl>,
    contexts: Seq<ThreadContext>,
    lines: Seq<FlatPtxLine>,
    init: ThreadState,
    ns: Seq<nat>,
    ends: Seq<WarpState>,
    after: Map<int, int>,
    words: Map<int, real>,
    w: Seq<Cell>,
    f: Seq<Float>,
)
    requires
        static_f32(s),
        family(lines, contexts, init, ns, ends),
        spec_state_well_formed(init),
        grid_completion(init.mem, after, traces(ends)),
        merged_words(ends, words),
        f32_binding(s, inp, params, contexts[0], init.mem),
        f32_accesses_allowed(s, inp, contexts[0], grid_events(traces(ends))),
        tracking(s, inp, contexts[0], grid_events(traces(ends)), w),
        w.len() == f.len(),
        forall|i: int|
            0 <= i < w.len() ==> {
                let c = #[trigger] w[i];
                let a = f32_address(contexts[0], c.buffer, seq![c.index as int]);
                &&& required(s, c)
                &&& exists|t: int, j: int| #[trigger] writer_models(inp, ends, t, j, a, f[i])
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
    hide(family);
    hide(grid_completion);
    hide(merged_words);
    hide(f32_binding);
    hide(models);
    hide(ideal_word);
    hide(spec_load_u32_le);
    hide(spec_bytes_initialized);
    let ctx = contexts[0];
    let ts = traces(ends);
    assert forall|i: int| 0 <= i < w.len() implies {
        let c = #[trigger] w[i];
        let a = f32_address(ctx, c.buffer, seq![c.index as int]);
        &&& required(s, c)
        &&& a % 4 == 0 ==> merged_value(inp, init, after, words, a, f[i])
    } by {
        let c = w[i];
        let a = f32_address(ctx, c.buffer, seq![c.index as int]);
        if a % 4 == 0 {
            let (t, j) = choose|t: int, j: int| writer_models(inp, ends, t, j, a, f[i]);
            assert(writes_byte(ts[t][j], a));
            assert(thread_writes_byte(ts, t, a));
            memory::lemma_writer(lines, contexts, init, ns, ends, after, words, t, a);
        }
    }
    assert forall|a: int| #[trigger] unwritten(ts, a) implies preserved(init, after, words, a) by {
        memory::lemma_unwritten(lines, contexts, init, ns, ends, after, words, a);
    }
    lemma_image(s, inp, params, ctx, init, ts, after, words, w, f);
}

} // verus!
