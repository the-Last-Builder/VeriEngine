//! One physical service history supplies every warp's final lanes and rounds.
use super::*;
use verikernel_model::launch::placement::{self, Placement};
use verikernel_model::satisfaction::grid::{cta, joint};
use verikernel_model::satisfaction::grouped::realization::Requests;

verus! {

pub open spec fn represents(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    contexts: Seq<ThreadContext>,
    runs: Seq<Run>,
    r: cta::Return,
) -> bool {
    forall|h: int|
        0 <= h < cta::warps(l) ==> {
            let x = (#[trigger] r.end.xs[h]).group;
            &&& group::represents(
                s,
                inp,
                joint::members(contexts, h),
                runs.subrange(32 * h, 32 * h + 32),
                x.warp,
            )
            &&& runs[32 * h].steps == x.round
            &&& forall|lane: int|
                0 <= lane < 32 ==> (#[trigger] runs[32 * h + lane]).steps == runs[32 * h].steps
        }
}

pub open spec fn returned_for(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
    place: Placement,
    q: Requests,
    runs: Seq<Run>,
) -> bool {
    exists|r: cta::Return| #[trigger]
        cta::returned(l, p, contexts, mem, place, q, r) && represents(s, l, inp, contexts, runs, r)
}

pub open spec fn returned(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    c: int,
    runs: Seq<Run>,
) -> bool {
    &&& runs.len() == l.block[0]
    &&& forall|t: int|
        0 <= t < runs.len() ==> (#[trigger] runs[t]).writes@.len() == runs[t].values@.len()
    &&& forall|
        inp: InputState,
        base: ThreadContext,
        mem: Map<int, int>,
        choices: spec_fn(nat, nat) -> int,
        place: Placement,
        q: Requests,
    |
        f32_binding(s, &inp, l.params@, base, mem) && placement::admissible(l, place)
            ==> #[trigger] returned_for(
            s,
            p,
            l,
            &inp,
            cta::members(l, grid_contexts(l, base, choices), c),
            mem,
            place,
            q,
            runs,
        )
}

} // verus!
