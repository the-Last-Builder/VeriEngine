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

/// One warp at a time up to its next collective stop. This is a witness
/// schedule, not a scheduling assumption about the device. Charge each
/// fetched lane, including the terminal fetch, against the grid allowance.
pub(in crate::scalar) fn replay(
    guide: &mut Guide,
    k: &Prepared,
    c: u64,
    remaining: &mut usize,
) -> (out: Result<Vec<Run>, (usize, Stop)>)
    requires
        grid_geometry(&k.launch),
        k.launch.block[0] % 32 == 0,
        c < grid_ctas(&k.launch),
        static_f32(&k.contract),
        k.module.lines@ == kernel_lines(&k.program),
        k.jumps.bound(k.module.lines@),
        old(guide).sound(&k.contract),
    ensures
        final(guide).sound(&k.contract),
        out is Ok ==> returned(&k.contract, &k.program, &k.launch, c as int, out->Ok_0@),
        out is Err ==> out->Err_0.0 * 32 < k.launch.block[0],
{
    hide(witness::reached);
    hide(witness::positioned);
    hide(returned_for);
    let (mut ws, mut shared) = match witness::begin(k, c) {
        Ok(state) => state,
        Err(stop) => return Err((0, stop)),
    };
    let mut cur = issue::Cursor { g: 0, barrier: None };
    let mut epoch = 0usize;
    let ghost mut done = Seq::<int>::empty();
    loop
        invariant
            guide.sound(&k.contract),
            cur.g < ws.len(),
            epoch + *remaining <= usize::MAX,
            witness::running(k, c as int, ws@, &shared, epoch, cur.g as int, cur.boundary(), done),
        decreases *remaining,
    {
        let active = cur.g;
        if *remaining < 32 {
            let a = &ws[active];
            return Err((active, Stop::Budget { pc: a.pc, steps: a.steps }));
        }
        *remaining -= 32;
        cur =
        match issue::serve(
            guide,
            k,
            &mut ws,
            &mut shared,
            epoch,
            cur,
            active,
            Ghost(c as int),
            Ghost(done),
        ) {
            Ok((next, _)) => next,
            Err(stop) => return Err((active, stop)),
        };
        proof {
            done = done.push(active as int);
        }
        if cur.g == ws.len() {
            let Some(pc) = cur.barrier else {
                return match retired::finish(
                    Ghost(k),
                    Ghost(c),
                    ws,
                    Ghost(&shared),
                    Ghost(epoch),
                    Ghost(done),
                ) {
                    Ok(runs) => Ok(runs),
                    Err(stop) => Err((0, stop)),
                };
            };
            proof {
                witness::lemma_release(k, c as int, ws@, &shared, epoch, pc as nat, done);
            }
            epoch += 1;
            cur = issue::Cursor { g: 0, barrier: None };
        }
    }
}

} // verus!
