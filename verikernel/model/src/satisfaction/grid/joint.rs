//! Whole-warp execution. A group is a fixed contiguous slice of the launch, not
//! a set of matching PCs. The physical, ideal and event projections share one
//! reached return per group. Each entry in the length vector counts one group's
//! committed rounds; Ret is the terminal fetch, not another committed round.
use super::*;
use crate::warp::rounds::{self, WarpState};
use verimath_model::analysis::Cut;
use vstd::arithmetic::div_mod::*;
use vstd::arithmetic::mul::*;

pub mod memory;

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

/// A family covers exactly the flattened x grid. No lane can be borrowed
/// from the next CTA to complete a partial warp.
pub proof fn lemma_members(
    l: &CoreLaunch,
    base: ThreadContext,
    choices: spec_fn(nat, nat) -> int,
    g: int,
)
    requires
        grid_geometry(l),
        l.block[0] % 32 == 0,
        0 <= g,
        32 * g < grid_threads(l),
    ensures
        32 * g + 32 <= grid_threads(l),
        rounds::participants(members(grid_contexts(l, base, choices), g)),
{
    let b = l.block[0] as int;
    let t = g * 32;
    let cta = t / b;
    let tid = t % b;
    lemma_thread_coords(l, t as nat);
    lemma_fundamental_div_mod(b, 32);
    lemma_fundamental_div_mod(t, b);
    lemma_mul_is_associative(cta, b / 32, 32);
    assert(tid == 32 * (g - cta * (b / 32)));
    lemma_fundamental_div_mod_converse(tid, 32, g - cta * (b / 32), 0);
    assert(tid + 32 <= b);
    crate::geometry::lemma_grid_index(l, cta as nat, (tid + 31) as nat);
    let contexts = members(grid_contexts(l, base, choices), g);
    assert forall|i: int| 0 <= i < 32 implies {
        let c = #[trigger] contexts[i];
        let f = contexts[0];
        &&& c.target_arch == f.target_arch
        &&& c.params_u32 == f.params_u32 && c.params_u64 == f.params_u64
        &&& c.coords.lane_id == i && c.coords.tid_x % 32 == i
        &&& c.coords.tid_x / 32 == f.coords.tid_x / 32
        &&& c.coords.tid_y == 0 && c.coords.tid_z == 0
        &&& c.coords.cta_x == f.coords.cta_x && c.coords.cta_y == f.coords.cta_y
        &&& c.coords.cta_z == f.coords.cta_z
        &&& c.coords.ncta_x == f.coords.ncta_x && c.coords.ncta_y == f.coords.ncta_y
        &&& c.coords.ncta_z == f.coords.ncta_z
    } by {
        crate::geometry::lemma_grid_index(l, cta as nat, (tid + i) as nat);
        lemma_thread_coords(l, (t + i) as nat);
        lemma_fundamental_div_mod_converse(tid + i, 32, tid / 32, i);
        assert(contexts[i] == grid_context(l, base, (t + i) as nat, choices));
    }
}

} // verus!
