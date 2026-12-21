//! Sparse ideal cell overrides for conflict-free isolated returns. The physical
//! image, not any thread's last view, supplies the bytes for decoding.
use super::*;
use crate::global_effects::*;
use crate::interference::*;
use crate::visibility::*;
use verimath_model::analysis::Cut;

verus! {

pub open spec fn defined_folds(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    ns: Seq<nat>,
) -> bool {
    &&& contexts.len() == ns.len()
    &&& forall|t: int|
        0 <= t < contexts.len() ==> #[trigger] ideal_after(lines, contexts[t], init, ns[t]) is Some
}

/// Membership in the union of local overrides. A missing fold is not a missing
/// override: completion requires every fold, separately from this membership test.
pub open spec fn supplied_override(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    ns: Seq<nat>,
    a: int,
    x: Cut,
) -> bool {
    exists|t: int|
        0 <= t < contexts.len() && match #[trigger] ideal_after(lines, contexts[t], init, ns[t]) {
            Some(v) => v.words.contains_pair(a, x),
            None => false,
        }
}

/// The union is relational: it cannot discard one contribution in favor of another.
pub open spec fn grid_ideal_completion(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    ns: Seq<nat>,
    after: Map<int, int>,
    words: Map<int, Cut>,
) -> bool {
    &&& isolated_returns(lines, contexts, init, ns)
    &&& grid_completion(init.mem, after, isolated_traces(lines, contexts, init, ns))
    &&& defined_folds(lines, contexts, init, ns)
    &&& forall|a: int, x: Cut| #[trigger]
        words.contains_pair(a, x) <==> supplied_override(lines, contexts, init, ns, a, x)
}

pub open spec fn grid_ideal_outputs_match(
    s: &OpSpec,
    inp: &InputState,
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    ns: Seq<nat>,
    after: Map<int, int>,
) -> bool {
    &&& contexts.len() > 0
    &&& exists|words: Map<int, Cut>|
        {
            &&& #[trigger] grid_ideal_completion(lines, contexts, init, ns, after, words)
            &&& ideal_image_matches(
                s,
                inp,
                contexts[0],
                ThreadState { mem: after, ..init },
                IdealValues { words, ..empty_ideal() },
            )
        }
}

/// Each context stays paired with its successful prefix length. Multiplicities
/// need not agree for this image theorem (unlike a coverage theorem).
pub open spec fn includes_runs(
    contexts: Seq<ThreadContext>,
    ns: Seq<nat>,
    other: Seq<ThreadContext>,
    ms: Seq<nat>,
) -> bool {
    forall|u: int|
        0 <= u < other.len() ==> exists|t: int|
            0 <= t < contexts.len() && #[trigger] contexts[t] == #[trigger] other[u] && ns[t]
                == ms[u]
}

} // verus!
