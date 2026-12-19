//! A dispatch edge into two consecutive producer instructions. This starts
//! at a divergent cut, not at kernel entry or a proof of publication.
use super::*;
use phase::credit::history::{
    generation::{self, Projection},
    Step,
};

verus! {

spec fn block(c: ThreadContext, q: Requests, coords: Arc<Vec<Reg32>>) -> Cta {
    let ret = FlatPtxLine::Ret;
    Cta {
        lines: seq![
            FlatPtxLine::Branch { target_label: 7 },
            init(),
            FlatPtxLine::Label { id: 6 },
            load(coords, 2),
            line(
                KernelInst::MbarrierArriveExpectTx {
                    target: MbarTarget::AddrReg { addr: Reg32 { id: 2 } },
                    tx_bytes: 16,
                },
            ),
            FlatPtxLine::Label { id: 7 },
            FlatPtxLine::Label { id: 8 },
            ret,
        ],
        ..window(c, q, ret, ret, ret).cta
    }
}

spec fn cut(pc: nat, peer: nat, round: nat) -> Live {
    let x = local(peer, round);
    let warp = rounds::WarpState {
        threads: x.group.warp.threads.update(31, state(pc)),
        ..x.group.warp
    };
    Live { xs: seq![local(4, 9), Local { group: Group { warp, ..x.group }, ..x }], ..live(x) }
}

proof fn branch(l: &CoreLaunch, c: ThreadContext, q: Requests, coords: Arc<Vec<Reg32>>)
    requires
        example(l),
    ensures
        fixed(block(c, q, coords)),
        dispatch::apply(l, placement(), block(c, q, coords), q, cut(2, 0, 10), 1) == Some(
            cut(3, 5, 11),
        ),
{
    hide(spec_exec_inst);
    hide(packet::service);
    hide(realization::response);
    hide(grouped::attempt);
    hide(crate::ideal::ideal_transfer);
    hide(initialized);
    hide(preserves);
    let ret = FlatPtxLine::Ret;
    reached(l, c, q, ret, ret, ret);
    let b = block(c, q, coords);
    let z = cut(2, 0, 10);
    let y = cut(3, 5, 11);
    let x = z.xs[1];
    let t = y.xs[1];
    reveal_with_fuel(spec_find_label_from, 7);
    assert(spec_find_label(b.lines, 7) == Some(5nat));
    assert(rounds::ordinary(
        b.lines,
        grouped::members(b.contexts, 1),
        10,
        x.group.warp,
        t.group.warp,
    ));
    lemma_work(b, 1, x, t.group.warp);
    assert(step(b, 1, x) == t);
    assert(words::advance(b.lines, x.group.warp, words::start()) =~= words::start());
    assert(z.views.update(1, words::start()) =~= y.views);
    assert(z.xs.update(1, t) =~= y.xs);
}

proof fn load_round(
    op: &OpSpec,
    inp: &InputState,
    l: &CoreLaunch,
    c: ThreadContext,
    q: Requests,
    coords: Arc<Vec<Reg32>>,
) -> (out: (Projection, producer::Round))
    requires
        example(l),
        buffer(op, coords),
    ensures
        ({
            let b = block(c, q, coords);
            let (d, r) = out;
            &&& d.launch == *l && d.placement == placement() && d.lines == b.lines
            &&& d.initial == phase::start(160, 1)
            &&& fixed(b)
            &&& producer::produce(d, b, cut(3, 5, 11), 1, 31, Seq::empty()) == Some(r)
            &&& generation::reached(d, seq![r.step]) == Some(r.ledger)
            &&& r.live == cut(4, 6, 12) && r.ledger.phase == d.initial
            &&& r.step == Step::Load(b.contexts[63], state(3), state(4))
        }),
{
    hide(spec_exec_inst);
    hide(dispatch::apply);
    hide(placement::binding);
    hide(tile::request);
    hide(phase::credit::service);
    hide(crate::ideal::ideal_transfer);
    let b = block(c, q, coords);
    let z = cut(3, 5, 11);
    branch(l, c, q, coords);
    assert(dispatch::apply(l, placement(), b, q, cut(2, 0, 10), 1) == Some(z));
    let d = Projection {
        op: *op,
        inp: *inp,
        launch: *l,
        binding: memory(),
        placement: placement(),
        lines: b.lines,
        initial: phase::start(160, 1),
    };
    let h = Seq::<Step>::empty();
    fetched(op, inp, l, coords, 2, b.contexts[63], b.lines, 3);
    assert(spec_state_well_formed(state(5)));
    let u = z.xs[1].group.warp;
    if producer::arm::waiting(b.lines, u, 31) {
        producer::arm::lemma_waiting(b.lines, u, 31, 0);
        assert(u.threads[0].p.len() == 0);
    }
    assert(producer::peers(b, z, 1, 31));
    let first = producer::produce(d, b, z, 1, 31, h);
    assert(first is Some);
    let r = first->Some_0;
    producer::lemma_produce(d, b, z, 1, 31, h, r);
    assert(r.step == Step::Load(b.contexts[63], state(3), state(4)));
    assert(r.ledger.loads[0].ticket.issuer.tid_x == 63);
    assert(r.live.xs[1].group.warp.threads =~= cut(4, 6, 12).xs[1].group.warp.threads);
    assert(r.live.xs =~= cut(4, 6, 12).xs);
    assert(r.live == cut(4, 6, 12));
    // A stalled peer cannot be substituted for its reached label successor.
    assert(r.live.xs[1].group.warp.threads[0].pc == 6);
    assert(cut(4, 5, 12).xs[1].group.warp.threads[0].pc == 5);
    assert(first != Some(producer::Round { live: cut(4, 5, 12), ..r }));
    // Two instruction lanes are not a permitted peer round.
    assert(cut(3, 3, 11).xs[1].group.warp.threads[0] == state(3));
    assert(!producer::peers(b, cut(3, 3, 11), 1, 31));
    assert(producer::produce(d, b, cut(3, 3, 11), 1, 31, h) is None);
    // A valid adjacent object is not the one addressed by the instruction.
    let other = Projection { initial: phase::start(168, 1), ..d };
    assert(producer::produce(other, b, z, 1, 31, h) is None);
    (d, r)
}

proof fn consecutive(
    op: &OpSpec,
    inp: &InputState,
    l: &CoreLaunch,
    c: ThreadContext,
    q: Requests,
    coords: Arc<Vec<Reg32>>,
)
    requires
        example(l),
        buffer(op, coords),
{
    hide(spec_exec_inst);
    hide(placement::binding);
    hide(tile::binding::descriptor);
    hide(tile::request);
    hide(phase::credit::service);
    hide(fixed);
    let b = block(c, q, coords);
    let (d, r) = load_round(op, inp, l, c, q, coords);
    let h = Seq::<Step>::empty();
    placed(l);
    assert(spec_state_well_formed(state(6)) && spec_state_well_formed(state(4)));
    assert(resolve_target(l, placement(), state(4), MbarTarget::AddrReg { addr: Reg32 { id: 2 } })
        == Some(160int));
    assert(tile::request(
        &d.op,
        &d.inp,
        l,
        d.binding,
        placement(),
        b.lines,
        b.contexts[63],
        state(4),
    ) is None) by {
        reveal(tile::request);
    }
    let u = r.live.xs[1].group.warp;
    if producer::arm::waiting(b.lines, u, 31) {
        producer::arm::lemma_waiting(b.lines, u, 31, 0);
        assert(u.threads[0].p.len() == 0);
    }
    assert(producer::peers(b, r.live, 1, 31));
    let next = producer::produce(d, b, r.live, 1, 31, h.push(r.step));
    assert(next is Some);
    let t = next->Some_0;
    producer::lemma_produce(d, b, r.live, 1, 31, h.push(r.step), t);
    assert(t.step == Step::Arrive(state(4), state(5)));
    assert(t.live.xs[1].group.warp.threads[0] == state(7));
    assert(t.live.xs[1].group.round == 13);
    assert(t.ledger.phase == (phase::Phase { pending: 0, debt: 16, ..d.initial }));
    assert(t.ledger.loads == r.ledger.loads);
    assert(h.push(r.step).push(t.step) =~= seq![r.step, t.step]);
    assert(generation::reached(d, seq![r.step, t.step]) == Some(t.ledger));
}

} // verus!
