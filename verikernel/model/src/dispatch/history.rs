//! Adaptive prefixes need not share a replay stream or even a request record.
use super::adaptive::*;
use super::*;
use crate::global_effects::*;
use crate::hazards::conditional::*;
use crate::hazards::*;
use crate::interference::*;
use crate::visibility::*;

verus! {

/// A fault is not a request for more service; it must be ruled out separately.
pub open spec fn spec_adaptive_pending(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    schedule: Seq<Service>,
    requests: spec_fn(nat, nat) -> int,
) -> bool {
    exists|t: nat|
        t < contexts.len() && {
            let states = #[trigger] spec_projection(schedule, t);
            states.len() == 0 || spec_is_next(
                lines,
                spec_with_choices(
                    contexts[t as int],
                    |_: nat| requests(t, (states.len() - 1) as nat),
                ),
                states.last(),
            )
        }
}

} // verus!
