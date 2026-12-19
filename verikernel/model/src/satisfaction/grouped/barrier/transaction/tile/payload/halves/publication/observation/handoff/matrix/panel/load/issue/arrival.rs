//! The unanimous wait falls through to the same physical BarSync as the
//! other warps. No barrier arrival has executed at this cut.
use super::*;

verus! {

/// The three executed rounds update the predicate and PC, not the word bank.
proof fn lemma_voter(g: Projection, w: wait::Cut, pc: nat)
    requires
        w.ready(g),
        vote::unanimous(g, w) matches Some(r) && r.outcome is Release,
        w.live.xs[w.warp].group.warp.threads[0].pc + 3 == pc,
        pc < w.cta.lines.len(),
        w.cta.lines[pc as int] == (FlatPtxLine::Inst { inst: KernelInst::BarSync }),
    ensures
        ({
            let y = vote::unanimous(g, w)->Some_0.live;
            let u = y.xs[w.warp].group.warp;
            &&& wait::framed(w, y)
            &&& u.threads[0].pc == pc
            &&& barrier::at_barrier(w.cta.lines, grouped::members(w.cta.contexts, w.warp), u)
            &&& forall|j: int|
                0 <= j < 32 ==> (#[trigger] u.threads[j]).r
                    == w.live.xs[w.warp].group.warp.threads[j].r
        }),
{
    hide(wait::attempt);
    hide(wait::Cut::ready);
    hide(wait::Cut::test);
    hide(generation::complete);
    hide(generation::reached);
    hide(Visit::waiting);
    hide(reuse::linked);
    hide(phase::credit::outstanding);
    hide(phase::waiting_for);
    hide(spec_step);
    hide(try_wait);
    hide(spec_state_well_formed);
    hide(dispatch::coherent);
    hide(barrier::released);
    hide(rounds::participants);
    reveal(vote::unanimous);
    wait::lemma_attempt(g, w, convergence::yes());
    let ts = vote::unanimous(g, w)->Some_0.live.xs[w.warp].group.warp.threads;
    assert forall|j: int| 0 <= j < 32 implies {
        let post = #[trigger] ts[j];
        &&& post.pc == pc && spec_state_well_formed(post)
        &&& post.r == w.live.xs[w.warp].group.warp.threads[j].r
    } by {
        assert(wait::executed(g, w, j, true, ts[j]));
    }
}

/// Eligibility of the voter witnesses release at every prior index. A
/// companion at the same epoch therefore has the same released visits.
proof fn lemma_companion(b: barrier::Cta, xs: Seq<barrier::Local>, voter: int, h: int)
    requires
        barrier::eligible(b, xs, voter),
        0 <= h < xs.len() && xs[h].group.status is Ready,
        xs[h].visits.len() == xs[voter].visits.len(),
    ensures
        barrier::eligible(b, xs, h),
{
    hide(barrier::fixed);
    assert forall|k: int| 0 <= k < xs[h].visits.len() implies #[trigger] barrier::released(
        b,
        xs,
        k,
        xs[h].visits[k],
    ) by {
        assert(barrier::released(b, xs, k, xs[voter].visits[k]));
        assert(xs[h].visits[k] == xs[voter].visits[k]);
    }
}

/// Only the companions already fetch the barrier at the paid cut. Derive
/// the all-warp starting state for any subsequent arrival permutation.
pub proof fn lemma_poised(
    g: Projection,
    a: Fetch,
    q: Request,
    w: wait::Cut,
    lane: int,
    bytes: ByteHistory,
    pc: nat,
)
    requires
        evidence(g, a, q, w, lane, bytes),
        w.live.xs[w.warp].group.warp.threads[0].pc + 3 == pc,
        pc < w.cta.lines.len(),
        w.cta.lines[pc as int] == (FlatPtxLine::Inst { inst: KernelInst::BarSync }),
        forall|h: int| 0 <= h < w.live.xs.len() ==> (#[trigger] w.live.views[h]).len() == 32,
        forall|h: int|
            0 <= h < w.live.xs.len() && h != w.warp ==> {
                let x = #[trigger] w.live.xs[h];
                &&& x.group.status is Ready && x.group.warp.threads[0].pc == pc
                &&& barrier::at_barrier(
                    w.cta.lines,
                    grouped::members(w.cta.contexts, h),
                    x.group.warp,
                )
            },
    ensures
        rendezvous::poised(a.publication.cta, bytes.inserted(g, a, q, w), epoch(a), pc),
        forall|h: int, j: int|
            0 <= h < a.publication.cta.warps && 0 <= j < 32 ==> (#[trigger] bytes.inserted(
                g,
                a,
                q,
                w,
            ).xs[h].group.warp.threads[j]).r == w.live.xs[h].group.warp.threads[j].r,
{
    hide(Fetch::request);
    hide(ByteHistory::protected);
    hide(input_valid);
    hide(arguments::bound);
    hide(Cut::ready);
    hide(Cut::observed);
    hide(Cut::delivered);
    hide(Cut::publish);
    hide(reuse::linked);
    hide(Request::supported);
    hide(record);
    hide(after);
    hide(keys);
    hide(dispatch::coherent);
    hide(init_log::reserved);
    hide(shared_log::bits);
    hide(shared_log::ideals);
    hide(shared_log::clear);
    hide(barrier::fixed);
    hide(barrier::released);
    hide(barrier::at_barrier);
    hide(wait::Cut::ready);
    hide(generation::complete);
    reveal(evidence);
    reveal(vote::paid);
    lemma_bind(g, a, q, w, lane, bytes);
    lemma_voter(g, w, pc);
    lemma_publish(g, a, q, bytes.cut(g, w, lane));
    let b = a.publication.cta;
    let z = bytes.inserted(g, a, q, w);
    assert(z.xs[w.warp].visits.len() == epoch(a));
    assert forall|h: int| 0 <= h < b.warps implies {
        let x = #[trigger] z.xs[h];
        &&& barrier::eligible(b, z.xs, h) && z.views[h].len() == 32
        &&& x.visits.len() == epoch(a) && x.group.warp.threads[0].pc == pc
        &&& barrier::at_barrier(b.lines, grouped::members(b.contexts, h), x.group.warp)
    } by {
        if h != w.warp {
            assert(z.xs[h] == w.live.xs[h]);
            lemma_companion(b, z.xs, w.warp, h);
        }
    }
}

/// Neither the setup operands nor the x4 destination capacities depend on
/// the predicate file, the current PC, or any other warp's registers.
pub proof fn lemma_inputs(
    b: barrier::Cta,
    z: Live,
    y: Live,
    pc: nat,
    h: int,
    d: Reg32,
    dst: [Reg32; 4],
    base: int,
    r: address::Registers,
)
    requires
        inputs(b, z, pc, h, d, dst, base, r),
        forall|j: int|
            0 <= j < 32 ==> (#[trigger] y.xs[h].group.warp.threads[j]).r
                == z.xs[h].group.warp.threads[j].r,
    ensures
        inputs(b, y, pc, h, d, dst, base, r),
{
}

} // verus!
