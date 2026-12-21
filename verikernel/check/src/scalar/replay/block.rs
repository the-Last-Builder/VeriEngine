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
        cells::binding(s, &inp, l.params@, base, mem) && placement::admissible(l, place)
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

/// Every shared probe can scan all previously populated 16-byte rows.
/// Count occurrences (not unique keys) over the entire launch and bound
/// their square before servicing a selection, including loop revisits.
fn charge_rows(k: &Prepared, pc: usize, used: &mut u64) -> (res: Result<(), Stop>) {
    if pc >= k.module.lines.len() {
        return Err(Stop::MissingReturn);
    }
    let FlatPtxLine::Inst { inst } = &k.module.lines[pc] else { return Ok(()) };
    let requested = match inst {
        KernelInst::StMatrixX4B16 { .. } | KernelInst::LdMatrixX4B16 { .. } => 32u64,
        KernelInst::WgmmaMmaAsyncSsBf16 { n_dim, .. } => 128 + 2 * (*n_dim as u64),
        KernelInst::WgmmaMmaAsyncRsBf16 { n_dim, .. } => 2 * (*n_dim as u64),
        _ => return Ok(()),
    };
    if let Some(next) = used.checked_add(requested) {
        if let Some(work) = next.checked_mul(next) {
            if work <= crate::scalar::WORK_LIMIT as u64 {
                *used = next;
                return Ok(());
            }
        }
    }
    Err(Stop::RowLimit { pc, used: *used, requested })
}

/// A witness schedule, not a device scheduling assumption. A collective
/// holds the frontier while lagging peers catch up. Charge all fetched lanes,
/// including every member of a joint selection and every terminal fetch.
pub(in crate::scalar) fn replay(
    guide: &mut Guide,
    k: &Prepared,
    c: u64,
    remaining: &mut usize,
    used_rows: &mut u64,
) -> (out: Result<Vec<Run>, (usize, Stop)>)
    requires
        grid_geometry(&k.launch),
        k.launch.block[0] % 32 == 0,
        c < grid_ctas(&k.launch),
        static_vectors(&k.contract),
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
    hide(witness::Invocation::valid);
    hide(needs_monitor);
    hide(verikernel_model::satisfaction::grouped::realization::trace);
    let (mut ws, mut shared) = match witness::begin(k, c) {
        Ok(state) => state,
        Err(stop) => return Err((0, stop)),
    };
    let mut monitor = if k.jumps.monitored() {
        let Some(m) = monitor::Monitor::new(ws.len()) else { return Err((0, Stop::RegisterLimit)) };
        proof {
            monitor::lemma_start(k, c as int, ws@, &shared, &m);
        }
        Some(m)
    } else {
        None
    };
    let mut cur = issue::Cursor { g: 0, barrier: None };
    let mut epoch = 0usize;
    let ghost mut done = Seq::<int>::empty();
    loop
        invariant
            guide.sound(&k.contract),
            cur.g < ws.len(),
            monitor is Some <==> needs_monitor(k.module.lines@),
            monitor is Some ==> monitor->Some_0.sized(ws.len() as int),
            monitor is Some ==> forall|x: witness::Invocation|
                x.valid(k) ==> #[trigger] monitor->Some_0.follows(k, c as int, done, x),
            epoch + *remaining <= usize::MAX,
            witness::running(k, c as int, ws@, &shared, epoch, cur.g as int, cur.boundary(), done),
        decreases *remaining,
    {
        let active;
        if let Some(ref mut m) = monitor {
            let pick = picks::select(k, ws.as_slice(), cur.g, remaining)?;
            active = pick.active;
            if let Err(stop) = charge_rows(k, ws[active].pc, used_rows) {
                return Err((active, stop));
            }
            cur =
            match m.serve(
                guide,
                k,
                &mut ws,
                &mut shared,
                epoch,
                cur,
                &pick,
                Ghost(c as int),
                Ghost(done),
            ) {
                Ok(next) => next,
                Err(stop) => return Err((active, stop)),
            };
        } else {
            active = cur.g;
            if *remaining < 32 {
                let a = &ws[active];
                return Err((active, Stop::Budget { pc: a.pc, steps: a.steps }));
            }
            *remaining -= 32;
            if let Err(stop) = charge_rows(k, ws[active].pc, used_rows) {
                return Err((active, stop));
            }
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
        }
        proof {
            done = done.push(active as int);
        }
        if cur.g == ws.len() {
            let Some(pc) = cur.barrier else {
                if let Some(ref m) = monitor {
                    if !m.consistent(Ghost(ws.len() as int)) {
                        return Err((active, Stop::Control { pc: ws[active].pc }));
                    }
                    if !m.drained() {
                        return Err(
                            (
                                active,
                                Stop::Ordering {
                                    pc: ws[active].pc,
                                    reason: retirement::proxy::Error::Pending,
                                },
                            ),
                        );
                    }
                };
                proof {
                    monitor::lemma_finish(k, c as int, done, monitor);
                }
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
            if let Some(ref mut m) = monitor {
                let ghost prior = *m;
                if let Err(reason) = m.release(epoch, pc) {
                    return Err((active, Stop::Ordering { pc, reason }));
                }
                proof {
                    assert forall|x: witness::Invocation| x.valid(k) implies #[trigger] m.follows(
                        k,
                        c as int,
                        done,
                        x,
                    ) by {
                        assert(prior.follows(k, c as int, done, x));
                    }
                }
            }
            proof {
                witness::lemma_release(k, c as int, ws@, &shared, epoch, pc as nat, done);
            }
            epoch += 1;
            cur = issue::Cursor { g: 0, barrier: None };
        }
    }
}

} // verus!
