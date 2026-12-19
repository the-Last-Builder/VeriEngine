//! Derive thread separation from cell permissions and global store multiplicity.
use super::*;
use crate::interference;

verus! {

/// Buffers with a writable cell cannot supply reads, even of another cell.
pub open spec fn disjoint(s: &OpSpec, inp: &InputState) -> bool {
    forall|b: u32, p: Shape| #[trigger]
        f32_cell(s, inp, b, p) && !protected_location(s, b as int, p) ==> !readable_buffer(
            s,
            b as int,
        )
}

/// The later starting byte belongs to both events. Its unique cell fixes
/// their full addresses and rules out a read paired with a write.
proof fn lemma_conflicting_stores(
    s: &OpSpec,
    inp: &InputState,
    params: Seq<CoreParamDecl>,
    ctx: ThreadContext,
    mem: Map<int, int>,
    left: Seq<MemoryEvent>,
    i: int,
    right: Seq<MemoryEvent>,
    j: int,
)
    requires
        binding(s, inp, params, ctx, mem),
        disjoint(s, inp),
        accesses_allowed(s, inp, ctx, left),
        accesses_allowed(s, inp, ctx, right),
        0 <= i < left.len(),
        0 <= j < right.len(),
        interference::conflicts(left[i], right[j]),
    ensures
        left[i].is_write && right[j].is_write,
        left[i].addr == right[j].addr,
{
    hide(binding);
    hide(f32_cell);
    hide(protected_location);
    hide(readable_buffer);
    hide(at);
    hide(width);
    let e = left[i];
    let f = right[j];
    let a = if e.addr < f.addr {
        f.addr
    } else {
        e.addr
    };
    let (b, p) = choose|b: u32, p: Shape| permitted_at(s, inp, ctx, e, b, p);
    assert(owns_byte(s, inp, ctx, b, p, a));
    lemma_access_byte(s, inp, params, ctx, mem, right, j, b, p, a);
    assert(!protected_location(s, b as int, p));
    assert(!readable_buffer(s, b as int));
}

pub proof fn lemma_conflict_free(
    s: &OpSpec,
    inp: &InputState,
    params: Seq<CoreParamDecl>,
    ctx: ThreadContext,
    mem: Map<int, int>,
    traces: Seq<Seq<MemoryEvent>>,
)
    requires
        binding(s, inp, params, ctx, mem),
        forall|t: int|
            0 <= t < traces.len() ==> accesses_allowed(s, inp, ctx, #[trigger] traces[t]),
        store_coverage(s, inp, ctx, interference::grid_events(traces)),
        disjoint(s, inp),
    ensures
        interference::conflict_free(traces),
{
    hide(binding);
    hide(accesses_allowed);
    hide(disjoint);
    hide(interference::conflicts);
    hide(interference::grid_events);
    hide(interference::grid_index);
    hide(interference::grid_origin);
    assert forall|t: int, i: int, u: int, j: int|
        interference::occurrence(traces, t, i) && interference::occurrence(traces, u, j) && t
            != u implies !interference::conflicts(
        #[trigger] traces[t][i],
        #[trigger] traces[u][j],
    ) by {
        if interference::conflicts(traces[t][i], traces[u][j]) {
            lemma_conflicting_stores(s, inp, params, ctx, mem, traces[t], i, traces[u], j);
            interference::lemma_grid_index(traces, t, i);
            interference::lemma_grid_index(traces, u, j);
            assert(interference::grid_index(traces, t, i) == interference::grid_index(
                traces,
                u,
                j,
            ));
        }
    }
}

} // verus!
