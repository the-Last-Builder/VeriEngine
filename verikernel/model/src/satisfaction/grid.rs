//! Return obligations for isolated threads and joint warp histories. Scheduling is
//! a separate obligation; this relation neither selects nor validates a launch.
use super::*;
use crate::geometry::*;
use crate::global_effects::*;
use crate::ideal::grid::*;
use crate::interference::*;
use verimath_model::analysis::Cut;

verus! {

/// `isolated_returns` enforces common parameter maps. Permissions are local,
/// but coverage counts every occurrence across threads. Both output checks use
/// the same completed bytes and the same physical prefixes from the program.
pub open spec fn grid_return(
    s: &OpSpec,
    p: &KernelProgram,
    inp: &InputState,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
    ns: Seq<nat>,
    after: Map<int, int>,
) -> bool {
    let lines = kernel_lines(p);
    let init = spec_initial_state_for_program(p, mem);
    let traces = isolated_traces(lines, contexts, init, ns);
    &&& contexts.len() > 0
    &&& isolated_returns(lines, contexts, init, ns)
    &&& conflict_free(traces)
    &&& forall|t: int|
        0 <= t < contexts.len() ==> cells::accesses_allowed(
            s,
            inp,
            #[trigger] contexts[t],
            spec_collect_trace_events(lines, contexts[t], init, ns[t]),
        )
    &&& cells::store_coverage(s, inp, contexts[0], grid_events(traces))
    &&& grid_completion(mem, after, traces)
    &&& grid_ideal_outputs_match(s, inp, lines, contexts, init, ns, after)
    &&& run_obligations(
        s,
        inp,
        &cells::image::observation(s, inp, contexts[0], after, traces, Storage::F32),
    )
}

/// Select the service domain before any return is chosen. A skipped site
/// is not permission to mix independent lane lengths with warp rounds.
/// A singleton still has its original scalar semantics: reaching a
/// collective faults, even though an untaken branch may contain one.
pub open spec fn warp_service(p: &KernelProgram, contexts: Seq<ThreadContext>) -> bool {
    contexts.len() > 1 && has_joint_site(kernel_lines(p))
}

pub open spec fn executed(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
    ns: Seq<nat>,
    after: Map<int, int>,
) -> bool {
    if !static_abi_launch(s, l) {
        contexts.len() > 0 && general::observed(s, p, l, inp, contexts[0], mem, ns, after)
    } else if needs_cta(kernel_lines(p)) {
        exists|
            e: cta::Environment,
            blocks: Seq<cta::Return>,
            ends: Seq<crate::warp::rounds::WarpState>,
            words: Map<int, Cut>,
        |
            cta::configured(l, e) && #[trigger] cta::completed(
                s,
                p,
                l,
                inp,
                contexts,
                mem,
                e,
                blocks,
                ns,
                after,
                ends,
                words,
            )
    } else if warp_service(p, contexts) {
        joint::returned(s, p, inp, contexts, mem, ns, after)
    } else {
        grid_return(s, p, inp, contexts, mem, ns, after)
    }
}

/// The endpoints may depend on the entire joint family, but not on
/// which output, ideal value or physical effect is being inspected.
pub open spec fn grid_execution(
    s: &OpSpec,
    p: &KernelProgram,
    inp: &InputState,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
) -> bool {
    if warp_service(p, contexts) {
        exists|ns: Seq<nat>, after: Map<int, int>|
            joint::returned(s, p, inp, contexts, mem, ns, after)
    } else {
        exists|ns: Seq<nat>, after: Map<int, int>| grid_return(s, p, inp, contexts, mem, ns, after)
    }
}

} // verus!
/// CTA-local shared state never contributes to another block's launch.
/// Each block has an independent placement, request stream, and physical
/// service witness. Only the final global effects are merged across blocks.
pub mod cta {
    use super::*;
    use crate::launch::placement::{self, Placement};
    use crate::satisfaction::grouped::{
        self,
        barrier::{self, service, Cta},
        realization::{self, dispatch::timeline, Live, Requests},
    };
    use crate::warp::rounds::WarpState;
    use verimath_model::analysis::Cut;

    verus! {

/// Placement is a launch choice, not a successful-execution filter. Requests
/// need no validation: any preference not offered by the target is ignored.
pub ghost struct Environment {
    pub placements: spec_fn(int) -> Placement,
    pub requests: spec_fn(int) -> Requests,
}

pub open spec fn configured(l: &CoreLaunch, e: Environment) -> bool {
    forall|c: int| 0 <= c < grid_ctas(l) ==> placement::admissible(l, #[trigger] (e.placements)(c))
}

pub open spec fn warps(l: &CoreLaunch) -> int {
    l.block[0] as int / 32
}

pub open spec fn members(l: &CoreLaunch, contexts: Seq<ThreadContext>, c: int) -> Seq<ThreadContext>
    recommends
        0 <= c < grid_ctas(l),
        contexts.len() == grid_threads(l),
{
    let start = c * l.block[0];
    contexts.subrange(start, start + l.block[0])
}

/// Physical service obtains every response from the reached warp, shared
/// history and target rules. No callback is consulted for a work result.
pub open spec fn launch(
    l: &CoreLaunch,
    p: &KernelProgram,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
) -> Cta {
    Cta {
        contexts,
        lines: kernel_lines(p),
        init: spec_initial_state_for_program(p, mem),
        warps: warps(l) as nat,
        work: |_, _| None,
    }
}

/// A completed sequence is a proof witness. `realization::outcome` proves
/// progress and the same end image for every eligible service history.
pub ghost struct Return {
    pub done: Seq<int>,
    pub end: Live,
}

pub open spec fn returned(
    l: &CoreLaunch,
    p: &KernelProgram,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
    place: Placement,
    q: Requests,
    r: Return,
) -> bool {
    let b = launch(l, p, contexts, mem);
    &&& realization::execute(l, place, b, q, r.done) == Some(r.end)
    &&& grouped::finished(service::groups(r.end.xs))
    &&& r.end.xs.len() == warps(l)
    &&& needs_monitor(b.lines) ==> timeline::ordered(
        b,
        realization::trace(l, place, b, q, r.done)->Some_0,
    )
}

pub open spec fn family(
    l: &CoreLaunch,
    p: &KernelProgram,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
    e: Environment,
    blocks: Seq<Return>,
    ns: Seq<nat>,
    ends: Seq<WarpState>,
) -> bool {
    let w = warps(l);
    &&& grid_geometry(l) && l.block[0] % 32 == 0 && contexts.len() == grid_threads(l)
    &&& blocks.len() == grid_ctas(l) && 0 < w
    &&& ends.len() == ns.len() == blocks.len() * w
    &&& forall|c: int|
        0 <= c < blocks.len() ==> returned(
            l,
            p,
            members(l, contexts, c),
            mem,
            (e.placements)(c),
            (e.requests)(c),
            #[trigger] blocks[c],
        )
    &&& forall|g: int|
        0 <= g < ends.len() ==> {
            let x = blocks[g / w].end.xs[g % w].group;
            &&& #[trigger] ends[g] == x.warp && ns[g] == x.round
        }
}

pub open spec fn completed(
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
) -> bool {
    &&& family(l, p, contexts, mem, e, blocks, ns, ends)
    &&& joint::observed(s, p, inp, contexts, mem, after, ends, words)
}

pub open spec fn execution(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
    e: Environment,
) -> bool {
    exists|
        blocks: Seq<Return>,
        ns: Seq<nat>,
        after: Map<int, int>,
        ends: Seq<WarpState>,
        words: Map<int, Cut>,
    | #[trigger]
        completed(s, p, l, inp, contexts, mem, e, blocks, ns, after, ends, words)
}

} // verus!
    /// A grid observation records one physical service log per CTA. Different
/// blocks can stutter independently; no block or warp has a fairness premise.
pub mod progress {
        use super::*;
        use crate::satisfaction::grouped::realization::outcome;

        verus! {

pub open spec fn logs(blocks: Seq<Return>) -> Seq<Seq<int>> {
    Seq::new(blocks.len(), |c: int| blocks[c].done)
}

/// Each entry charges one physical selection, including Ret.
pub open spec fn services(s: Seq<Seq<int>>) -> nat
    decreases s.len(),
{
    if s.len() == 0 {
        0
    } else {
        services(s.drop_last()) + s.last().len()
    }
}

pub open spec fn run(
    l: &CoreLaunch,
    p: &KernelProgram,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
    e: Environment,
    c: int,
    s: Seq<int>,
) -> Option<Live> {
    let b = launch(l, p, members(l, contexts, c), mem);
    realization::execute(l, (e.placements)(c), b, (e.requests)(c), s)
}

pub open spec fn reached(
    l: &CoreLaunch,
    p: &KernelProgram,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
    e: Environment,
    s: Seq<Seq<int>>,
) -> bool {
    &&& s.len() == grid_ctas(l)
    &&& forall|c: int| 0 <= c < s.len() ==> run(l, p, contexts, mem, e, c, #[trigger] s[c]) is Some
}

/// Enabledness looks only at the reached physical states, never at a
/// completed family or at the outcome of the next service.
pub open spec fn enabled(
    l: &CoreLaunch,
    p: &KernelProgram,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
    e: Environment,
    s: Seq<Seq<int>>,
) -> bool {
    exists|c: int, g: int|
        0 <= c < s.len() && #[trigger] barrier::warpgroup::ready(
            launch(l, p, members(l, contexts, c), mem),
            run(l, p, contexts, mem, e, c, s[c])->Some_0.xs,
            g,
        )
}

pub open spec fn same_image(
    l: &CoreLaunch,
    p: &KernelProgram,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
    e: Environment,
    blocks: Seq<Return>,
    s: Seq<Seq<int>>,
) -> bool {
    &&& s.len() == blocks.len()
    &&& forall|c: int|
        0 <= c < s.len() ==> {
            &&& (#[trigger] s[c]).len() == blocks[c].done.len()
            &&& run(l, p, contexts, mem, e, c, s[c]) == Some(blocks[c].end)
        }
}

pub open spec fn extends(s: Seq<Seq<int>>, t: Seq<Seq<int>>) -> bool {
    &&& s.len() == t.len()
    &&& forall|c: int|
        0 <= c < s.len() ==> {
            &&& (#[trigger] s[c]).len() <= t[c].len()
            &&& t[c].take(s[c].len() as int) == s[c]
        }
}

/// Observations can coalesce arbitrarily many selections. If any selection
/// is ready, some block must eventually receive service, possibly another.
pub open spec fn serviced(
    l: &CoreLaunch,
    p: &KernelProgram,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
    e: Environment,
    history: spec_fn(nat) -> Seq<Seq<int>>,
) -> bool {
    &&& forall|i: nat| reached(l, p, contexts, mem, e, #[trigger] history(i))
    &&& forall|i: nat, j: nat| i < j ==> extends(#[trigger] history(i), #[trigger] history(j))
    &&& forall|i: nat|
        enabled(l, p, contexts, mem, e, #[trigger] history(i)) ==> exists|j: nat, c: int|
            i < j && 0 <= c < history(i).len() && (#[trigger] history(j)[c]).len() > history(
                i,
            )[c].len()
}

} // verus!
    }
}

/// Whole-warp execution. A group is a fixed contiguous slice of the launch, not
/// a set of matching PCs. The physical, ideal and event projections share one
/// reached return per group. Each entry in the length vector counts one group's
/// committed rounds; Ret is the terminal fetch, not another committed round.
pub mod joint {
    use super::*;
    use crate::warp::rounds::{self, WarpState};
    use verimath_model::analysis::Cut;
    use vstd::arithmetic::div_mod::*;
    use vstd::arithmetic::mul::*;

    verus! {

pub open spec fn members(contexts: Seq<ThreadContext>, g: int) -> Seq<ThreadContext>
    recommends
        0 <= g && g * 32 + 32 <= contexts.len(),
{
    contexts.subrange(g * 32, g * 32 + 32)
}

pub open spec fn family(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    ns: Seq<nat>,
    ends: Seq<WarpState>,
) -> bool {
    &&& 0 < ends.len() == ns.len()
    &&& contexts.len() == 32 * ends.len()
    &&& forall|g: int|
        0 <= g < ends.len() ==> rounds::returned(
            lines,
            members(contexts, g),
            init,
            ns[g],
            #[trigger] ends[g],
        )
}

pub open spec fn lane_ideal(ends: Seq<WarpState>, t: int) -> IdealValues
    recommends
        0 <= t < 32 * ends.len(),
{
    ends[t / 32].ideals[t % 32]
}

pub open spec fn traces(ends: Seq<WarpState>) -> Seq<Seq<MemoryEvent>> {
    Seq::new(32 * ends.len(), |t: int| ends[t / 32].traces[t % 32])
}

/// Include every ideal store override; the physical completion supplies the
/// other words. Two different values for the same address cannot both fit.
pub open spec fn supplied(ends: Seq<WarpState>, a: int, x: Cut) -> bool {
    exists|t: int|
        0 <= t < ends.len() * 32 && (#[trigger] lane_ideal(ends, t)).words.contains_pair(a, x)
}

pub open spec fn merged_words(ends: Seq<WarpState>, words: Map<int, Cut>) -> bool {
    forall|a: int, x: Cut| #[trigger] words.contains_pair(a, x) <==> supplied(ends, a, x)
}

pub open spec fn completed(
    s: &OpSpec,
    p: &KernelProgram,
    inp: &InputState,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
    ns: Seq<nat>,
    after: Map<int, int>,
    ends: Seq<WarpState>,
    words: Map<int, Cut>,
) -> bool {
    let init = spec_initial_state_for_program(p, mem);
    &&& family(kernel_lines(p), contexts, init, ns, ends)
    &&& observed(s, p, inp, contexts, mem, after, ends, words)
}

/// Every grouped execution, regardless of its local synchronization rules,
/// owes the same conflict check, ideal stores and completed byte observation.
pub open spec fn observed(
    s: &OpSpec,
    p: &KernelProgram,
    inp: &InputState,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
    after: Map<int, int>,
    ends: Seq<WarpState>,
    words: Map<int, Cut>,
) -> bool {
    let init = spec_initial_state_for_program(p, mem);
    let events = traces(ends);
    let ctx = contexts[0];
    &&& conflict_free(events)
    &&& cells::accesses_allowed(s, inp, ctx, grid_events(events))
    &&& cells::store_coverage(s, inp, ctx, grid_events(events))
    &&& grid_completion(mem, after, events)
    &&& merged_words(ends, words)
    &&& ideal_image_matches(
        s,
        inp,
        ctx,
        ThreadState { mem: after, ..init },
        IdealValues { words, ..empty_ideal() },
    )
    &&& run_obligations(
        s,
        inp,
        &cells::image::observation(s, inp, ctx, after, events, Storage::F32),
    )
}

pub open spec fn returned(
    s: &OpSpec,
    p: &KernelProgram,
    inp: &InputState,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
    ns: Seq<nat>,
    after: Map<int, int>,
) -> bool {
    exists|ends: Seq<WarpState>, words: Map<int, Cut>| #[trigger]
        completed(s, p, inp, contexts, mem, ns, after, ends, words)
}

} // verus!
    /// One byte image and one sparse ideal overlay for the same reached warps.
pub mod memory {
        use super::*;
        use crate::visibility::*;
        use crate::warp::rounds::memory::*;
        use verimath_model::analysis::Cut;

        verus! {

/// The lane-local facts needed to merge global images. The history producing
/// each endpoint and the proof of conflict freedom are separate obligations.
pub open spec fn framed(init: ThreadState, ns: Seq<nat>, ends: Seq<WarpState>) -> bool {
    let ts = traces(ends);
    &&& spec_state_well_formed(init)
    &&& 0 < ends.len() == ns.len()
    &&& forall|g: int| 0 <= g < ends.len() ==> rounds::full(#[trigger] ends[g])
    &&& forall|g: int, l: int|
        0 <= g < ends.len() && 0 <= l < 32 ==> spec_state_well_formed(#[trigger] ends[g].threads[l])
    &&& forall|t: int, a: int|
        0 <= t < ts.len() ==> #[trigger] trace_byte_effect(
            init.mem,
            ends[t / 32].threads[t % 32].mem,
            ts[t],
            a,
        )
    &&& forall|t: int| 0 <= t < ts.len() ==> lane_events(#[trigger] ts[t], ns[t / 32])
    &&& forall|t: int, a: int|
        0 <= t < ts.len() && #[trigger] lane_ideal(ends, t).words.dom().contains(a)
            ==> thread_writes_byte(ts, t, a)
}

/// The last store, not necessarily the first witness of a write, determines
/// all four bytes and the optional override. None clears any earlier override.
pub open spec fn writer_image(
    init: ThreadState,
    ns: Seq<nat>,
    ends: Seq<WarpState>,
    after: Map<int, int>,
    words: Map<int, Cut>,
    t: int,
    i: int,
    a: int,
) -> bool {
    let ts = traces(ends);
    let end = ends[t / 32].threads[t % 32];
    &&& latest_store(ts, t, i, a)
    &&& f32_store_at(ts[t], i, a)
    &&& ts[t][i].step_index < ns[t / 32]
    &&& forall|u: int, j: int| #[trigger] latest_store(ts, u, j, a) ==> u == t && j == i
    &&& lane_ideal(ends, t).words.get(a) == words.get(a)
    &&& forall|b: int| a <= b < a + 4 ==> #[trigger] after[b] == ts[t][i].bytes[b - a]
    &&& spec_bytes_initialized(after, a, 4)
    &&& spec_bytes_initialized(end.mem, a, 4)
    &&& spec_load_u32_le(after, a) == spec_load_u32_le(end.mem, a)
    &&& ideal_word(ThreadState { mem: after, ..init }, IdealValues { words, ..empty_ideal() }, a)
        == ideal_word(end, lane_ideal(ends, t), a)
}

} // verus!
    }
}

/// Transfer an isolated grid return to the actual requests and their synchronized
/// image. Terminal views need not contain the final bytes.
pub mod observation {
    use super::*;
    use crate::coherence::observation::adaptive::*;
    use crate::coherence::observation::*;
    use crate::coherence::*;
    use crate::dispatch::adaptive::*;
    use crate::dispatch::*;
    use verimath_model::analysis::Cut;

    verus! {

pub open spec fn requested_result(
    s: &OpSpec,
    p: &KernelProgram,
    inp: &InputState,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
    schedule: Seq<Service>,
    requests: spec_fn(nat, nat) -> int,
    reference_after: Map<int, int>,
) -> bool {
    let lines = kernel_lines(p);
    let init = spec_initial_state_for_program(p, mem);
    let actual = requested_traces(lines, contexts, schedule, requests);
    &&& grid_completion(mem, reference_after, actual)
    &&& cells::store_coverage(s, inp, contexts[0], grid_events(actual))
    &&& forall|after: Map<int, int>| #[trigger]
        grid_completion(mem, after, actual) ==> {
            &&& after == reference_after
            &&& run_obligations(
                s,
                inp,
                &cells::image::observation(s, inp, contexts[0], after, actual, Storage::F32),
            )
            &&& exists|words: Map<int, Cut>|
                requested_ideal_completion(lines, contexts, init, schedule, requests, after, words)
            &&& forall|words: Map<int, Cut>| #[trigger]
                requested_ideal_completion(lines, contexts, init, schedule, requests, after, words)
                    ==> ideal_image_matches(
                    s,
                    inp,
                    contexts[0],
                    ThreadState { mem: after, ..init },
                    IdealValues { words, ..empty_ideal() },
                )
        }
}

} // verus!
}

/// Safety of the attempts already serviced, without requiring a complete schedule.
pub mod prefix {
    use super::*;
    use crate::coherence::observation::adaptive::*;
    use crate::coherence::*;
    use crate::dispatch::adaptive::*;
    use crate::dispatch::*;
    use crate::footprint::*;
    use crate::hazards::conditional::*;
    use crate::visibility::*;

    verus! {

pub open spec fn requested_prefix_safe(
    s: &OpSpec,
    p: &KernelProgram,
    inp: &InputState,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
    schedule: Seq<Service>,
    requests: spec_fn(nat, nat) -> int,
    choices: spec_fn(nat, nat) -> int,
    ns: Seq<nat>,
) -> bool {
    let family = spec_rebound_contexts(contexts, choices);
    let lines = kernel_lines(p);
    let init = spec_initial_state_for_program(p, mem);
    let actual = requested_traces(lines, contexts, schedule, requests);
    let isolated = isolated_traces(lines, family, init, ns);
    &&& conflict_free(actual)
    &&& forall|t: int|
        0 <= t < contexts.len() ==> {
            let events = #[trigger] actual[t];
            &&& events.len() <= isolated[t].len()
            &&& events == isolated[t].take(events.len() as int)
            &&& cells::accesses_allowed(s, inp, contexts[t], events)
        }
    &&& forall|i: int|
        0 <= i < schedule.len() ==> {
            let service = #[trigger] schedule[i];
            let t = service.thread;
            let k = spec_projection(schedule.take(i), t).len();
            let ctx = spec_with_choices(contexts[t as int], |_: nat| requests(t, k));
            let reference = spec_trace_state_after(lines, family[t as int], init, k);
            &&& t < contexts.len()
            &&& k <= ns[t as int]
            &&& spec_same_private(service.state, reference)
            &&& !(spec_step(lines, ctx, service.state) is Faulted)
            &&& spec_attempted_load(lines, service.state) matches Some((addr, width))
                ==> spec_same_load_bytes(service.state, reference, addr, width)
        }
}

} // verus!
}
