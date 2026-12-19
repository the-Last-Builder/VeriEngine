//! A full-warp replay returns one joint endpoint per warp for each
//! realization. The flattened lanes retain that endpoint's exact stores.
use super::super::completion::joint as merge;
use super::super::ledger::group as ledger;
use super::super::replay::group as replay;
use super::*;
use verikernel_model::satisfaction::grid::joint;
use verikernel_model::warp::rounds::{self, WarpState};
use verimath_model::analysis::Cut;

verus! {

pub(super) open spec fn observed(
    s: &OpSpec,
    inp: &InputState,
    contexts: Seq<ThreadContext>,
    runs: Seq<Run>,
    ends: Seq<WarpState>,
) -> bool {
    &&& contexts.len() == runs.len() == 32 * ends.len()
    &&& forall|t: int|
        0 <= t < runs.len() ==> {
            let r = #[trigger] runs[t];
            &&& tracking(s, inp, contexts[t], joint::traces(ends)[t], r.writes@)
            &&& image::represented(
                s,
                inp,
                contexts[t],
                ends[t / 32].threads[t % 32],
                joint::lane_ideal(ends, t),
                r.writes@,
                r.values@,
            )
        }
}

proof fn lemma_endpoints(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    base: ThreadContext,
    mem: Map<int, int>,
    choices: spec_fn(nat, nat) -> int,
    runs: Seq<Run>,
) -> (pair: (Seq<nat>, Seq<WarpState>))
    requires
        grid_geometry(l),
        cells::binding(s, inp, l.params@, base, mem),
        ledger::groups(s, p, l, runs),
        runs.len() == grid_threads(l),
    ensures
        ({
            let contexts = grid_contexts(l, base, choices);
            &&& joint::family(
                kernel_lines(p),
                contexts,
                spec_initial_state_for_program(p, mem),
                pair.0,
                pair.1,
            )
            &&& observed(s, inp, contexts, runs, pair.1)
        }),
{
    hide(tracking);
    hide(image::represented);
    hide(rounds::path);
    hide(cells::binding);
    lemma_grid_threads(l);
    let n = runs.len() / 32;
    let lines = kernel_lines(p);
    let contexts = grid_contexts(l, base, choices);
    let init = spec_initial_state_for_program(p, mem);
    let ns = Seq::new(n, |g: int| ledger::rows(runs, g)[0].steps as nat);
    let ends = Seq::new(
        n,
        |g: int|
            {
                let members = joint::members(contexts, g);
                choose|end: WarpState| #[trigger]
                    rounds::returned(
                        lines,
                        members,
                        init,
                        ledger::rows(runs, g)[0].steps as nat,
                        end,
                    ) && replay::represents(s, inp, members, ledger::rows(runs, g), end)
            },
    );
    assert forall|g: int| 0 <= g < n implies {
        let members = joint::members(contexts, g);
        &&& rounds::returned(lines, members, init, ns[g], #[trigger] ends[g])
        &&& replay::represents(s, inp, members, ledger::rows(runs, g), ends[g])
    } by {
        let members = joint::members(contexts, g);
        assert(replay::returned(s, p, l, g, ledger::rows(runs, g)));
        assert(replay::returned_for(s, p, inp, members, mem, ledger::rows(runs, g)));
        let rs = ledger::rows(runs, g);
        let end = choose|end: WarpState| #[trigger]
            rounds::returned(lines, members, init, rs[0].steps as nat, end) && replay::represents(
                s,
                inp,
                members,
                rs,
                end,
            );
        assert(ns[g] == rs[0].steps as nat);
        assert(rounds::returned(lines, members, init, rs[0].steps as nat, end));
        assert(ends[g] == end);
    }
    assert(joint::family(lines, contexts, init, ns, ends));
    lemma_lanes(s, inp, contexts, runs, ends);
    (ns, ends)
}

pub(super) proof fn lemma_lanes(
    s: &OpSpec,
    inp: &InputState,
    contexts: Seq<ThreadContext>,
    runs: Seq<Run>,
    ends: Seq<WarpState>,
)
    requires
        contexts.len() == runs.len() == 32 * ends.len(),
        forall|g: int|
            0 <= g < ends.len() ==> replay::represents(
                s,
                inp,
                joint::members(contexts, g),
                ledger::rows(runs, g),
                #[trigger] ends[g],
            ),
    ensures
        observed(s, inp, contexts, runs, ends),
{
    hide(tracking);
    hide(image::represented);
    assert forall|t: int| 0 <= t < runs.len() implies {
        let r = #[trigger] runs[t];
        &&& tracking(s, inp, contexts[t], joint::traces(ends)[t], r.writes@)
        &&& image::represented(
            s,
            inp,
            contexts[t],
            ends[t / 32].threads[t % 32],
            joint::lane_ideal(ends, t),
            r.writes@,
            r.values@,
        )
    } by {
        let g = t / 32;
        let lane = t % 32;
        assert(0 <= g < ends.len());
        assert(replay::represents(
            s,
            inp,
            joint::members(contexts, g),
            ledger::rows(runs, g),
            ends[g],
        ));
        assert(joint::members(contexts, g)[lane] == contexts[t]);
        assert(ledger::rows(runs, g)[lane] == runs[t]);
        assert(joint::traces(ends)[t] == ends[g].traces[lane]);
    }
}

proof fn lemma_writers(
    s: &OpSpec,
    inp: &InputState,
    contexts: Seq<ThreadContext>,
    runs: Seq<Run>,
    ends: Seq<WarpState>,
    w: Seq<Cell>,
    f: Seq<Float>,
)
    requires
        contexts.len() > 0,
        observed(s, inp, contexts, runs, ends),
        image_pairs(images(runs), w, f),
        forall|t: int|
            0 <= t < contexts.len() ==> (#[trigger] contexts[t]).params_u64
                == contexts[0].params_u64,
    ensures
        forall|i: int|
            0 <= i < w.len() ==> {
                let c = #[trigger] w[i];
                let a = element::at(s, contexts[0], c.buffer, seq![c.index as int]);
                &&& required(s, c)
                &&& exists|t: int, j: int| #[trigger]
                    merge::writer_models(
                        formula::old_at(s, inp),
                        ends,
                        t,
                        j,
                        a,
                        buffer_dtype_at(s, c.buffer as int),
                        f[i],
                    )
            },
{
    hide(tracking);
    hide(merge::writer_models);
    hide(ideal_cell);
    hide(element::load);
    hide(spec_bytes_initialized);
    let ts = joint::traces(ends);
    let rs = images(runs);
    assert forall|t: int| 0 <= t < rs.len() implies tracking(
        s,
        inp,
        contexts[t],
        #[trigger] ts[t],
        rs[t].writes,
    ) by {
        assert(rs[t].writes == runs[t].writes@);
    }
    // The existential mentions the value projection as well as the cell.
    // Keep its witness opaque outside the proof for that pair.
    assert forall|i: int| #![trigger w[i]] #![trigger f[i]] 0 <= i < w.len() implies {
        let c = w[i];
        let a = element::at(s, contexts[0], c.buffer, seq![c.index as int]);
        &&& required(s, c)
        &&& exists|t: int, j: int| #[trigger]
            merge::writer_models(
                formula::old_at(s, inp),
                ends,
                t,
                j,
                a,
                buffer_dtype_at(s, c.buffer as int),
                f[i],
            )
    } by {
        let c = w[i];
        let a = element::at(s, contexts[0], c.buffer, seq![c.index as int]);
        let (t, k, j) = lemma_origin(s, inp, contexts, ts, rs, c, f[i]);
        assert(rs[t] == runs[t].image());
        assert(required(s, c));
        assert(merge::writer_models(
            formula::old_at(s, inp),
            ends,
            t,
            j,
            a,
            buffer_dtype_at(s, c.buffer as int),
            f[i],
        )) by {
            reveal(merge::writer_models);
        }
    }
}

pub(super) proof fn lemma_observation(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    base: ThreadContext,
    mem: Map<int, int>,
    choices: spec_fn(nat, nat) -> int,
    runs: Seq<Run>,
    w: Seq<Cell>,
    f: Seq<Float>,
    ns: Seq<nat>,
    ends: Seq<WarpState>,
) -> (out: (Map<int, int>, Map<int, Cut>))
    requires
        spec_valid(s),
        static_vectors(s),
        cells::binding(s, inp, l.params@, base, mem),
        forall|b: int|
            0 <= b < s.domain.buffers@.len() ==> #[trigger] access_at(s, b) != Some(Access::InOut),
        observed(s, inp, grid_contexts(l, base, choices), runs, ends),
        joint::memory::framed(spec_initial_state_for_program(p, mem), ns, ends),
        paired(runs, w, f),
        covered(s, w),
        outputs::verified(s, w, f),
    ensures
        joint::observed(s, p, inp, grid_contexts(l, base, choices), mem, out.0, ends, out.1),
{
    hide(spec_valid);
    hide(spec_initial_state_for_program);
    hide(image::represented);
    hide(ideal_image_matches);
    hide(merge::writer_models);
    hide(outputs_numeric_satisfied);
    hide(effects_satisfied);
    hide(grid_completion);
    hide(joint::merged_words);
    let contexts = grid_contexts(l, base, choices);
    let init = spec_initial_state_for_program(p, mem);
    lemma_grid_initial_state(s, p, l, inp, base, mem);
    let ts = joint::traces(ends);
    let events = grid_events(ts);
    let ctx = contexts[0];
    lemma_grid_context_binding(s, l, inp, base, mem, 0, choices, base.scalar_choices);
    assert forall|t: int| 0 <= t < contexts.len() implies (#[trigger] contexts[t]).params_u64
        == ctx.params_u64 by {};
    lemma_image_pairs(runs, w, f);
    let rs = images(runs);
    assert forall|t: int| 0 <= t < rs.len() implies tracking(
        s,
        inp,
        contexts[t],
        #[trigger] ts[t],
        rs[t].writes,
    ) by {
        assert(rs[t].writes == runs[t].writes@);
    }
    assert forall|t: int| 0 <= t < rs.len() implies #[trigger] rs[t].writes.no_duplicates() by {
        assert(tracking(s, inp, contexts[t], ts[t], rs[t].writes));
    }
    assert(image_unique(rs));
    lemma_grid_tracking(s, inp, l.params@, contexts, mem, ts, rs, w);
    lemma_complete(s, inp, ctx, events, w);
    lemma_writers(s, inp, contexts, runs, ends, w, f);
    let (after, words) = crate::model_proofs::satisfaction_grid::joint_memory::lemma_completion(
        init,
        ns,
        ends,
    );
    merge::lemma_merged_image(s, inp, l.params@, ctx, init, ns, ends, after, words, w, f);
    outputs::lemma_image(
        s,
        inp,
        l.params@,
        ctx,
        mem,
        ThreadState { mem: after, ..init },
        IdealValues { words, ..empty_ideal() },
        ts,
        w,
        f,
    );
    crate::model_proofs::effects_ownership::image::lemma_effects(
        s,
        inp,
        l.params@,
        ctx,
        mem,
        after,
        ts,
        Storage::F32,
    );
    assert(s.numerics.min_acc_dtype.is_acc_float());
    match s.numerics.min_acc_dtype {
        Storage::F32 | Storage::F16 | Storage::Bf16 => {},
        _ => {},
    }
    assert(run_obligations(
        s,
        inp,
        &cells::image::observation(s, inp, ctx, after, ts, Storage::F32),
    ));
    (after, words)
}

pub(super) proof fn lemma_execution(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    base: ThreadContext,
    mem: Map<int, int>,
    choices: spec_fn(nat, nat) -> int,
    runs: Seq<Run>,
    w: Seq<Cell>,
    f: Seq<Float>,
)
    requires
        spec_valid(s),
        static_vectors(s),
        grid_geometry(l),
        has_joint_site(kernel_lines(p)),
        cells::binding(s, inp, l.params@, base, mem),
        forall|b: int|
            0 <= b < s.domain.buffers@.len() ==> #[trigger] access_at(s, b) != Some(Access::InOut),
        ledger::assembled(s, p, l, runs, w, f),
        covered(s, w),
        outputs::verified(s, w, f),
    ensures
        grid_execution(s, p, inp, grid_contexts(l, base, choices), mem),
{
    hide(spec_valid);
    hide(spec_initial_state_for_program);
    hide(observed);
    hide(joint::observed);
    hide(rounds::returned);
    hide(joint::memory::framed);
    let contexts = grid_contexts(l, base, choices);
    let lines = kernel_lines(p);
    let init = spec_initial_state_for_program(p, mem);
    lemma_grid_initial_state(s, p, l, inp, base, mem);
    let (ns, ends) = lemma_endpoints(s, p, l, inp, base, mem, choices, runs);
    crate::model_proofs::satisfaction_grid::joint_memory::lemma_framed(
        lines,
        contexts,
        init,
        ns,
        ends,
    );
    let (after, words) = lemma_observation(s, p, l, inp, base, mem, choices, runs, w, f, ns, ends);
    assert(joint::completed(s, p, inp, contexts, mem, ns, after, ends, words));
    assert(joint::returned(s, p, inp, contexts, mem, ns, after));
}

} // verus!
