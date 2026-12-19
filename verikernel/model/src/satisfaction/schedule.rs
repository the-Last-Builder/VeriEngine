//! Independent-thread service for programs without collective sites. Raw
//! attempted accesses need no visibility premise. Completion and progress
//! have independent visibility and service assumptions.
use super::grid::observation::*;
use super::grid::prefix::*;
use super::grid::*;
use super::*;
use crate::coherence::*;
use crate::dispatch::adaptive::*;
use crate::dispatch::history::*;
use crate::dispatch::*;
use crate::hazards::conditional::*;
use crate::visibility::*;

verus! {

/// The final image belongs to the same physical services and requests as
/// the return, both for a finite continuation and for each stable prefix.
pub open spec fn completed_services(
    s: &OpSpec,
    p: &KernelProgram,
    inp: &InputState,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
    done: Seq<Service>,
    requests: spec_fn(nat, nat) -> int,
) -> bool {
    &&& spec_all_requested_returned(kernel_lines(p), contexts, done, requests)
    &&& exists|after: Map<int, int>| #[trigger]
        requested_result(s, p, inp, contexts, mem, done, requests, after)
}

} // verus!
