//! A uniform stop closes one warp's part of the sweep. Only arrival advances the PC.
use super::*;
use banks::Warp;
use fragments::{accumulator, values};
use verikernel_model::launch::placement;
use verikernel_model::satisfaction::{
    grid::joint,
    grouped::{
        barrier::{self, Cta},
        realization::*,
    },
};
use verikernel_model::warp::rounds;
use verimath_check::graph::formula::*;

verus! {

pub(super) proof fn lemma_barrier(
    k: &Prepared,
    b: Cta,
    g: int,
    u: int,
    a: &Warp,
    d: &Warp,
    inp: &InputState,
    mem: Map<int, int>,
    p: placement::Placement,
    q: Requests,
    s: Seq<int>,
    epoch: nat,
    end: Option<Option<nat>>,
    z: Live,
    contexts: Seq<ThreadContext>,
) -> (t: Live)
    requires
        static_vectors(&k.contract),
        b.lines == k.module.lines@,
        placement::admissible(&k.launch, p),
        execute(&k.launch, p, b, q, s) == Some(z),
        service::fresh(z),
        epochs::frontier(b, z.xs, epoch, g, end),
        0 <= g < b.warps,
        contexts == joint::members(b.contexts, g),
        rounds::participants(contexts),
        contexts[0].target_arch == k.launch.target_arch,
        forall|i: int|
            0 <= i < 32 ==> {
                let c = #[trigger] contexts[i];
                &&& c.coords == thread_coords(&k.launch, (u * 32 + i) as nat)
                &&& cells::binding(&k.contract, inp, k.launch.params@, c, mem)
            },
        a.ready(&k.contract, inp, &k.launch, p, contexts, z.xs[g].group.warp, z.views[g]),
        a.steps == z.xs[g].group.round,
        a.pc < b.lines.len(),
        b.lines[a.pc as int] == (FlatPtxLine::Inst { inst: KernelInst::BarSync }),
        end is None || end == Some(Some(a.pc as nat)),
        d.lanes@ == a.lanes@,
        d.pairs@ == a.pairs@,
        d.coords == a.coords,
        d.pc == a.pc + 1,
        d.steps == a.steps + 1,
    ensures
        execute(&k.launch, p, b, q, s.push(g)) == Some(t),
        service(&k.launch, p, b, q, z, g) == Some(t),
        service::fresh(t),
        epochs::frontier(b, t.xs, epoch, g + 1, Some(Some(a.pc as nat))),
        t.seen == z.seen,
        t.views == z.views,
        forall|h: int| 0 <= h < b.warps && h != g ==> #[trigger] t.xs[h] == z.xs[h],
        d.ready(&k.contract, inp, &k.launch, p, contexts, t.xs[g].group.warp, t.views[g]),
        d.steps == t.xs[g].group.round,
{
    hide(execute);
    hide(barrier::step);
    hide(spec_state_well_formed);
    hide(State::represents);
    hide(address::placed);
    hide(registers::represented);
    hide(image::represented);
    hide(coverage::tracking);
    hide(values::represents);
    hide(values::pair);
    hide(verikernel_model::satisfaction::grouped::advances);
    hide(verikernel_model::satisfaction::grouped::terminal);
    hide(barrier::at_work);
    hide(placement::admissible);
    hide(cells::binding);
    service::lemma_selected(b, epoch, g, end, z);
    let pre = z.xs[g].group.warp;
    assert(pre.threads[0].pc == a.pc);
    crate::model_proofs::satisfaction_grouped::barrier::lemma_arrival(b, g, z.xs[g]);
    let t = service::lemma_arrive(b, &k.launch, p, q, s, epoch, g, end, z, a.pc as nat);
    let post = t.xs[g].group.warp;
    assert forall|i: int|
        #![trigger d.lanes@[i]]
        #![trigger post.threads[i]]
        #![trigger d.coords@[i]]
        0 <= i < 32 implies {
        let lane = d.lanes@[i];
        let y = post.threads[i];
        &&& d.coords@[i] == contexts[i].coords
        &&& d.pc == y.pc
        &&& spec_state_well_formed(y)
        &&& lane.represents(&k.contract, inp, contexts[i], y, post.ideals[i], post.traces[i])
        &&& address::placed(&k.contract, &k.launch, p, &lane.addr, contexts[i], y)
    } by {
        reveal(State::represents);
        let lane = a.lanes@[i];
        let x = pre.threads[i];
        let y = post.threads[i];
        let v = pre.ideals[i];
        address::lemma_frame(&k.contract, &lane.addr, contexts[i], x, y);
        registers::lemma_frame(lane.bank@, old_at(&k.contract, inp), x, v, y, v);
        image::lemma_frame(&k.contract, inp, contexts[i], x, v, y, v, lane.writes@, lane.values@);
    }
    assert forall|bank: &[Vec<Option<[Float; 2]>>]| #[trigger]
        bank@ == d.pairs@ implies values::represents(
        bank,
        post,
        t.views[g],
        old_at(&k.contract, inp),
    ) by {
        reveal(values::represents);
        assert(values::represents(bank, pre, z.views[g], old_at(&k.contract, inp)));
        assert forall|i: int| 0 <= i < 32 implies {
            let row = bank[i]@;
            &&& row.len() == (#[trigger] post.threads[i]).r.len()
            &&& forall|id: u32|
                id < row.len() && (#[trigger] row[id as int]) is Some ==> values::pair(
                    post.threads[i],
                    t.views[g][i],
                    id,
                    row[id as int]->Some_0,
                    old_at(&k.contract, inp),
                )
        } by {
            let row = bank[i]@;
            assert(post.threads[i].r == pre.threads[i].r);
            assert forall|id: u32|
                id < row.len() && (#[trigger] row[id as int]) is Some implies values::pair(
                post.threads[i],
                t.views[g][i],
                id,
                row[id as int]->Some_0,
                old_at(&k.contract, inp),
            ) by {
                accumulator::lemma_pair_frame(
                    pre.threads[i],
                    post.threads[i],
                    z.views[g][i],
                    id,
                    row[id as int]->Some_0,
                    old_at(&k.contract, inp),
                );
            }
        }
    }
    t
}

pub(super) proof fn lemma_return(
    k: &Prepared,
    b: Cta,
    g: int,
    u: int,
    a: &Warp,
    inp: &InputState,
    mem: Map<int, int>,
    p: placement::Placement,
    q: Requests,
    s: Seq<int>,
    epoch: nat,
    end: Option<Option<nat>>,
    z: Live,
    contexts: Seq<ThreadContext>,
) -> (t: Live)
    requires
        static_vectors(&k.contract),
        b.lines == k.module.lines@,
        placement::admissible(&k.launch, p),
        execute(&k.launch, p, b, q, s) == Some(z),
        service::fresh(z),
        epochs::frontier(b, z.xs, epoch, g, end),
        0 <= g < b.warps,
        contexts == joint::members(b.contexts, g),
        rounds::participants(contexts),
        contexts[0].target_arch == k.launch.target_arch,
        forall|i: int|
            0 <= i < 32 ==> {
                let c = #[trigger] contexts[i];
                &&& c.coords == thread_coords(&k.launch, (u * 32 + i) as nat)
                &&& cells::binding(&k.contract, inp, k.launch.params@, c, mem)
            },
        a.ready(&k.contract, inp, &k.launch, p, contexts, z.xs[g].group.warp, z.views[g]),
        a.steps == z.xs[g].group.round,
        a.pc < b.lines.len(),
        b.lines[a.pc as int] == FlatPtxLine::Ret,
        end is None || end == Some(None),
    ensures
        execute(&k.launch, p, b, q, s.push(g)) == Some(t),
        service(&k.launch, p, b, q, z, g) == Some(t),
        service::fresh(t),
        epochs::frontier(b, t.xs, epoch, g + 1, Some(None)),
        t.seen == z.seen,
        t.views == z.views,
        forall|h: int| 0 <= h < b.warps && h != g ==> #[trigger] t.xs[h] == z.xs[h],
        a.ready(&k.contract, inp, &k.launch, p, contexts, t.xs[g].group.warp, t.views[g]),
        a.steps == t.xs[g].group.round,
{
    hide(execute);
    hide(placement::admissible);
    hide(cells::binding);
    hide(spec_exec_inst);
    service::lemma_selected(b, epoch, g, end, z);
    let w = z.xs[g].group.warp;
    assert forall|i: int| 0 <= i < 32 implies spec_step(
        b.lines,
        contexts[i],
        #[trigger] w.threads[i],
    ) == StepOutcome::Terminated(w.threads[i]) by {
        assert(w.threads[i].pc == a.pc);
    }
    service::lemma_retire(b, &k.launch, p, q, s, epoch, g, end, z)
}

} // verus!
