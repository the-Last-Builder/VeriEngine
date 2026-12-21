//! Finite schedules under conditional local visibility. Applying this memory
//! law requires independent exclusion of foreign writers at loaded locations.
//! Service order does not impose a global order on visible writes.
use crate::dispatch::*;
use crate::effects::*;
use crate::ir::*;
use crate::operational::*;
use crate::visibility::*;
use vstd::prelude::*;

pub mod observation;
pub mod sys;

verus! {

pub open spec fn spec_coherent_schedule(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    schedule: Seq<Service>,
) -> bool {
    &&& spec_raw_schedule(lines, contexts, init, schedule)
    &&& forall|t: nat|
        t < contexts.len() ==> {
            let states = #[trigger] spec_projection(schedule, t);
            states.len() > 0 ==> spec_local_visibility(lines, contexts[t as int], init, states)
        }
}

} // verus!
