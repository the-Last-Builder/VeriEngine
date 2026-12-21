//! Synchronized CTA barrier, with one tick per participant.
use super::collective_times::*;
use super::simulation::*;

verus! {

pub open spec fn barrier_post(x: CtaState, pc: nat) -> CtaState {
    CtaState {
        threads: Seq::new(128, |t: int| spec_with_pc(x.threads[t], pc + 1)),
        vclock: Seq::new(128, |t: int| vclock_tick(joined(x), t)),
        tma_acquired: Seq::new(128, |_: int| tma_acq_join_range(x.tma_acquired, 0, 128)),
        bar_epoch: Seq::new(128, |t: int| x.bar_epoch[t] + 1),
        ..x
    }
}

pub open spec fn barrier(r: Ring, x: CtaState, u: CtaState, pc: nat) -> bool {
    &&& pc < r.lines.len() && r.at(pc) == FlatPtxLine::Inst { inst: KernelInst::BarSync }
    &&& forall|t: int|
        0 <= t < 128 ==> (#[trigger] x.threads[t]).pc == pc && x.bar_epoch[t] == x.bar_epoch[0]
            && x.block_branch_history[t] == x.block_branch_history[0]
    &&& u == barrier_post(x, pc)
}

pub proof fn barrier_step(b: Block, r: Ring, x: CtaState, u: CtaState, pc: nat)
    requires
        b.ctx.len() == 128,
        barrier(r, x, u, pc),
        cta_state_shapes(x, 128),
        cta_state_shapes(u, 128),
    ensures
        b.step(r, x, u),
{
    reveal(cta_step);
    let n = b.ctx.len();
    let merged_vc = vclock_join_range(x.vclock, 0, n as int, n);
    let merged_acq = tma_acq_join_range(x.tma_acquired, 0, n as int);
    assert(Seq::new(n, |t: int| vclock_tick(merged_vc, t)) =~= u.vclock);
    assert(Seq::new(n, |_: int| merged_acq) =~= u.tma_acquired);
    assert(r.lines[pc as int] == FlatPtxLine::Inst { inst: KernelInst::BarSync });
}

pub proof fn transfer(d: Change, z: Sync, u: CtaState, pc: nat)
    requires
        d.valid(),
        z.aligned(),
        d.a.legal(z.x),
        barrier(d.a, z.x, u, pc),
    ensures
        d.a.legal(u),
        barrier(d.b, z.y, barrier_post(z.y, pc), pc),
        z.pair(u, barrier_post(z.y, pc)).aligned(),
        d.a.outside(u),
{
    let r = d.a;
    let x = z.x;
    let y = z.y;
    let v = barrier_post(y, pc);
    r.classify(pc);
    assert(r.site(pc));
    assert(!r.inside(pc));
    assert(x.threads[0].pc == pc);

    assert(r.outside(u));
    assert(r.at(pc) == d.b.at(pc));
    assert(v.threads =~= u.threads);
    assert(v.bar_epoch =~= u.bar_epoch);
    assert(v.tma_acquired =~= u.tma_acquired);
    z.collective(false);
    assert(v.vclock =~= collective_clock(y, false));
    assert(u.vclock =~= collective_clock(x, false));
}

} // verus!
