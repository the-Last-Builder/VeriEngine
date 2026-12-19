//! Execute the first BarSync after publication in a single-warp CTA.
use super::*;
use run::rendezvous;

verus! {

/// The requester need not be the initializer. The sole arrival releases
/// this generation and advances every lane, without issuing a request.
pub proof fn lemma_acquire(l: &CoreLaunch, p: Placement, w: Publication, pc: nat, lane: int) -> (z:
    Live)
    requires
        published(l, p, w),
        w.cta.warps == 1,
        eligible(w.cta, w.after.xs, 0),
        dispatch::coherent(w.after),
        w.after.views[0].len() == 32,
        rounds::full(w.after.xs[0].group.warp),
        pc < w.cta.lines.len(),
        w.cta.lines[pc as int] == (FlatPtxLine::Inst { inst: KernelInst::BarSync }),
        forall|i: int|
            0 <= i < 32 ==> {
                let s = #[trigger] w.after.xs[0].group.warp.threads[i];
                &&& s.pc == pc && spec_state_well_formed(s)
            },
        reserved(w.after.seen, w.init.phase.address),
        0 <= lane < 32,
    ensures
        w.warp == 0,
        available(l, p, w, seq![0int], z, 0, lane),
        preserves(l, p, w, w.after, seq![0int], z),
        z.seen == w.after.seen && z.views == w.after.views,
        dispatch::coherent(z) && eligible(w.cta, z.xs, 0),
        ({
            let x = w.after.xs[0];
            let k = x.visits.len();
            &&& z.xs[0] == step(w.cta, 0, x)
            &&& released(w.cta, z.xs, k as int, pc)
            &&& rendezvous::advanced(x, z.xs[0], k, pc)
        }),
{
    hide(published);
    hide(reserved);
    hide(dispatch::coherent);
    hide(run::steps);
    hide(step);
    hide(released);
    hide(rounds::participants);
    hide(spec_state_well_formed);
    hide(spec_with_pc);
    reveal(available);
    let b = w.cta;
    let a = w.after;
    let x = a.xs[0];
    let k = x.visits.len();
    assert(w.warp == 0) by {
        lemma_published(l, p, w);
    }
    assert(rounds::participants(grouped::members(b.contexts, 0)));
    assert(at_barrier(b.lines, grouped::members(b.contexts, 0), x.group.warp));
    assert(rendezvous::poised(b, a, k, pc));
    let order = seq![0int];
    rendezvous::lemma_ascending(b.warps);
    assert(order =~= Seq::new(b.warps, |g: int| g));
    let t = rendezvous::lemma_rendezvous(l, p, b, w.choices, a, k, pc, order);
    assert(rendezvous::advanced(x, t.live.xs[0], k, pc));
    t.live
}

} // verus!
