//! Global memory facts from the block histories that actually returned.
use super::*;
use crate::satisfaction::grouped::realization::outcome;
use crate::warp::rounds;
use verimath_model::analysis::Cut;
use vstd::arithmetic::div_mod::*;

verus! {

pub proof fn lemma_lane_frame(
    l: &CoreLaunch,
    p: &KernelProgram,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
    e: Environment,
    blocks: Seq<Return>,
    ns: Seq<nat>,
    ends: Seq<WarpState>,
    t: int,
    a: int,
) -> (last: Option<int>)
    requires
        family(l, p, contexts, mem, e, blocks, ns, ends),
        spec_state_well_formed(spec_initial_state_for_program(p, mem)),
        0 <= t < 32 * ends.len(),
    ensures
        ({
            let g = t / 32;
            let lane = t % 32;
            let ts = joint::traces(ends);
            &&& rounds::full(ends[g])
            &&& spec_state_well_formed(ends[g].threads[lane])
            &&& trace_byte_effect(mem, ends[g].threads[lane].mem, ts[t], a)
            &&& rounds::memory::lane_events(ts[t], ns[g])
            &&& joint::lane_ideal(ends, t).words.dom().contains(a) ==> thread_writes_byte(ts, t, a)
            &&& cell::last_start(ts[t], a, last)
            &&& match last {
                None => !joint::lane_ideal(ends, t).words.dom().contains(a),
                Some(i) => {
                    let c = g / warps(l);
                    let b = launch(l, p, members(l, contexts, c), mem);
                    let r = realization::trace(
                        l,
                        (e.placements)(c),
                        b,
                        (e.requests)(c),
                        blocks[c].done,
                    );
                    &&& r is Some
                    &&& outcome::logged_source(
                        b,
                        r->Some_0,
                        g % warps(l),
                        lane,
                        i,
                        ts[t][i],
                        joint::lane_ideal(ends, t).words.get(a),
                    )
                },
            }
        }),
{
    hide(realization::trace);
    hide(outcome::logged_source);
    hide(trace_byte_effect);
    let g = t / 32;
    let lane = t % 32;
    lemma_fundamental_div_mod(t, 32);
    lemma_member(l, p, contexts, mem, e, blocks, ns, ends, g);
    let c = g / warps(l);
    let b = launch(l, p, members(l, contexts, c), mem);
    let r = blocks[c];
    let last = outcome::lemma_lane_memory(
        l,
        (e.placements)(c),
        b,
        (e.requests)(c),
        r.done,
        r.end,
        g % warps(l),
        lane,
        a,
    );
    let ts = joint::traces(ends);
    assert(ts[t] == ends[g].traces[lane]);
    if let Some(i) = last {
        assert(writes_byte(ts[t][i], a));
        assert(thread_writes_byte(ts, t, a));
    }
    last
}

/// The same frame used by the joint image merge, including for warps that
/// synchronized or communicated through shared memory during their run.
pub proof fn lemma_framed(
    l: &CoreLaunch,
    p: &KernelProgram,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
    e: Environment,
    blocks: Seq<Return>,
    ns: Seq<nat>,
    ends: Seq<WarpState>,
)
    requires
        family(l, p, contexts, mem, e, blocks, ns, ends),
        spec_state_well_formed(spec_initial_state_for_program(p, mem)),
    ensures
        joint::memory::framed(spec_initial_state_for_program(p, mem), ns, ends),
{
    hide(realization::execute);
    hide(trace_byte_effect);
    vstd::arithmetic::mul::lemma_mul_inequality(1, blocks.len() as int, warps(l));
    let ts = joint::traces(ends);
    assert forall|g: int| 0 <= g < ends.len() implies rounds::full(#[trigger] ends[g]) by {
        lemma_fundamental_div_mod_converse(32 * g, 32, g, 0);
        lemma_lane_frame(l, p, contexts, mem, e, blocks, ns, ends, 32 * g, 0);
    }
    assert forall|g: int, lane: int|
        0 <= g < ends.len() && 0 <= lane < 32 implies spec_state_well_formed(
        #[trigger] ends[g].threads[lane],
    ) by {
        lemma_fundamental_div_mod_converse(32 * g + lane, 32, g, lane);
        lemma_lane_frame(l, p, contexts, mem, e, blocks, ns, ends, 32 * g + lane, 0);
    }
    assert forall|t: int, a: int| 0 <= t < ts.len() implies #[trigger] trace_byte_effect(
        mem,
        ends[t / 32].threads[t % 32].mem,
        ts[t],
        a,
    ) by {
        lemma_lane_frame(l, p, contexts, mem, e, blocks, ns, ends, t, a);
    }
    assert forall|t: int| 0 <= t < ts.len() implies rounds::memory::lane_events(
        #[trigger] ts[t],
        ns[t / 32],
    ) by {
        lemma_lane_frame(l, p, contexts, mem, e, blocks, ns, ends, t, 0);
    }
    assert forall|t: int, a: int|
        0 <= t < ts.len() && #[trigger] joint::lane_ideal(ends, t).words.dom().contains(
            a,
        ) implies thread_writes_byte(ts, t, a) by {
        lemma_lane_frame(l, p, contexts, mem, e, blocks, ns, ends, t, a);
    }
}

/// Service order may differ. Each block still reaches the same live state
/// at the same cost, so both global images come from identical warp returns.
pub proof fn lemma_completion_unique(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
    e: Environment,
    blocks: Seq<Return>,
    ns: Seq<nat>,
    after: Map<int, int>,
    ends: Seq<WarpState>,
    words: Map<int, Cut>,
    other_blocks: Seq<Return>,
    other_ns: Seq<nat>,
    other_after: Map<int, int>,
    other_ends: Seq<WarpState>,
    other_words: Map<int, Cut>,
)
    requires
        completed(s, p, l, inp, contexts, mem, e, blocks, ns, after, ends, words),
        completed(
            s,
            p,
            l,
            inp,
            contexts,
            mem,
            e,
            other_blocks,
            other_ns,
            other_after,
            other_ends,
            other_words,
        ),
    ensures
        blocks.len() == other_blocks.len(),
        forall|c: int|
            #![trigger blocks[c]]
            #![trigger other_blocks[c]]
            0 <= c < blocks.len() ==> blocks[c].end == other_blocks[c].end && blocks[c].done.len()
                == other_blocks[c].done.len(),
        ns == other_ns,
        ends == other_ends,
        after == other_after,
        words == other_words,
{
    hide(realization::execute);
    hide(grouped::finished);
    hide(grid_completion);
    hide(joint::merged_words);
    hide(ideal_image_matches);
    hide(run_obligations);
    assert forall|c: int|
        #![trigger blocks[c]]
        #![trigger other_blocks[c]]
        0 <= c < blocks.len() implies blocks[c].end == other_blocks[c].end && blocks[c].done.len()
        == other_blocks[c].done.len() by {
        let b = launch(l, p, members(l, contexts, c), mem);
        let r = blocks[c];
        let u = other_blocks[c];
        outcome::lemma_prefix(
            l,
            (e.placements)(c),
            b,
            (e.requests)(c),
            r.done,
            r.end,
            u.done,
            u.end,
        );
    }
    assert forall|g: int| #![trigger ends[g]] #![trigger ns[g]] 0 <= g < ends.len() implies ends[g]
        == other_ends[g] && ns[g] == other_ns[g] by {
        lemma_member(l, p, contexts, mem, e, blocks, ns, ends, g);
        lemma_member(l, p, contexts, mem, e, other_blocks, other_ns, other_ends, g);
    }
    assert(ends =~= other_ends);
    assert(ns =~= other_ns);
    joint::memory::lemma_completion_unique(
        spec_initial_state_for_program(p, mem),
        ends,
        after,
        words,
        other_after,
        other_words,
    );
}

} // verus!
